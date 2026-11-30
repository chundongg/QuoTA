"""QuoTA: Pre-Call Quota Allocation via Tool-Conditioned Temporal Attention.

Core planner architectures, Anchored Differentiable Union-OR surrogate loss,
Largest-Remainder budget-conserving integer rounding, and Zero-Parameter
Quota-Weighted RRF evaluation kernel.
"""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from numba import njit, prange
except ImportError:  # Graceful pure-Python fallback if numba is not installed
    def njit(*args, **kwargs):
        def decorator(fn):
            return fn
        return decorator
    prange = range


# ==============================================================================
# 1. Differentiable Pre-Call Surrogate & Budget-Conserving Integer Rounding
# ==============================================================================

def soft_hit_200(shares: torch.Tensor, ranks: torch.Tensor, budget: float = 200.0, tau: float = 5.0) -> torch.Tensor:
    """Anchored smooth Probabilistic-OR hit surrogate at candidate budget B=200.

    Args:
        shares: (B_batch, M) continuous simplex allocation probabilities summing to 1.
        ranks:  (B_batch, M) 1-based rank of ground-truth item in each tool (>200 if missed).
        budget: Total candidate quota budget B (default: 200.0).
        tau:    Sigmoid smoothing temperature (default: 5.0).
    Returns:
        (B_batch,) smooth union hit probability in [0, 1].
    """
    q = budget * shares
    rr = ranks.to(q.dtype)
    base = torch.sigmoid((0.5 - rr) / tau)
    per = (torch.sigmoid((q - rr + 0.5) / tau) - base) / (1.0 - base).clamp_min(1e-7)
    per = per.clamp(0.0, 1.0) * ((ranks >= 1) & (ranks <= int(budget))).to(q.dtype)
    return 1.0 - torch.prod(1.0 - per, dim=1)


def anchored_quota_loss(
    logits: torch.Tensor,
    ranks: torch.Tensor,
    anchor_prior: torch.Tensor | None = None,
    lambda_anchor: float = 0.05,
    budget: float = 200.0,
    tau: float = 5.0,
) -> torch.Tensor:
    """Anchored Differentiable Union-OR training objective per sample.

    Combines negative expected union hit probability with optional symmetric KL
    anchoring toward the static validation-optimal prior p_anchor.
    """
    shares = F.softmax(logits, dim=-1)
    hit_prob = soft_hit_200(shares, ranks, budget=budget, tau=tau)
    loss = -hit_prob
    if anchor_prior is not None and lambda_anchor > 0.0:
        p0 = anchor_prior.to(shares.dtype).clamp_min(1e-8)
        ps = shares.clamp_min(1e-8)
        kl_fwd = (ps * (ps.log() - p0.log())).sum(dim=-1)
        kl_rev = (p0 * (p0.log() - ps.log())).sum(dim=-1)
        loss = loss + 0.5 * lambda_anchor * (kl_fwd + kl_rev)
    return loss


def integer_quota(shares: np.ndarray, budget: int = 200) -> np.ndarray:
    """Largest-Remainder (Hamilton) integer rounding guaranteeing sum_m q_{u,m} == budget."""
    raw = np.asarray(shares, dtype=np.float64)
    raw = raw / np.maximum(raw.sum(axis=1, keepdims=True), 1e-12) * budget
    q = np.floor(raw).astype(np.int32)
    for i in range(len(q)):
        rem = budget - int(q[i].sum())
        if rem > 0:
            order = np.argsort(-(raw[i] - q[i]), kind='stable')
            q[i, order[:rem]] += 1
    assert np.all(q >= 0) and np.all(q.sum(axis=1) == budget)
    return q


def rrf_weights(quotas: np.ndarray, scheme: str = 'log1p') -> np.ndarray:
    """Zero-parameter post-call fusion weights derived purely from pre-call quotas."""
    qf = quotas.astype(np.float64)
    if scheme == 'log1p':
        return np.log1p(qf)
    if scheme == 'equal':
        return (quotas > 0).astype(np.float64)
    if scheme == 'linear':
        return qf / 200.0
    if scheme == 'sqrt':
        return np.sqrt(qf / 200.0)
    raise ValueError(f'Unknown RRF weighting scheme: {scheme}')


# ==============================================================================
# 2. QuoTA & Ablation Planner Architectures
# ==============================================================================

class StatBackbone(nn.Module):
    """Two-layer MLP trunk encoding pre-call user/state summary features."""
    def __init__(self, in_dim: int = 28, hidden: tuple[int, int] = (128, 64)):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden[0]),
            nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
        )
        self.out_dim = hidden[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EventProjector(nn.Module):
    """Projects per-event item representation + relative temporal gap features to d=32."""
    def __init__(self, event_dim: int = 439, proj_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(event_dim, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Dropout(dropout),
        )

    def forward(self, seq_feat: torch.Tensor, seq_time: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([seq_feat, seq_time], dim=-1))


class GatedResidualFusion(nn.Module):
    """Safe negatively-biased gated residual fusion (b_gate = -2.5 => g_0 ≈ 0.076)."""
    def __init__(self, stat_dim: int = 64, hist_dim: int = 32, init_bias: float = -2.5):
        super().__init__()
        self.proj = nn.Linear(hist_dim, stat_dim)
        self.gate = nn.Linear(stat_dim, stat_dim)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, init_bias)

    def forward(self, h_stat: torch.Tensor, h_hist: torch.Tensor) -> torch.Tensor:
        return h_stat + torch.sigmoid(self.gate(h_stat)) * self.proj(h_hist)


class StatRouter(nn.Module):
    """QuoTA-Stat: Static user/context MLP planner without sequence cross-attention."""
    def __init__(self, in_dim: int = 20, out_dim: int = 9, hidden: tuple[int, int] = (128, 64)):
        super().__init__()
        self.backbone = StatBackbone(in_dim, hidden)
        self.head = nn.Linear(self.backbone.out_dim, out_dim)

    def forward(self, x: torch.Tensor, seq_feat=None, seq_time=None, seq_mask=None) -> torch.Tensor:
        return self.head(self.backbone(x))


class SeqMeanRouter(nn.Module):
    """QuoTA-Mean: Masked temporal mean pooling + safe gated residual."""
    def __init__(self, in_dim: int = 28, out_dim: int = 9, hidden: tuple[int, int] = (128, 64),
                 event_dim: int = 439, proj_dim: int = 32):
        super().__init__()
        self.backbone = StatBackbone(in_dim, hidden)
        self.ev_proj = EventProjector(event_dim, proj_dim)
        self.fusion = GatedResidualFusion(self.backbone.out_dim, proj_dim)
        self.head = nn.Linear(self.backbone.out_dim, out_dim)

    def forward(self, x: torch.Tensor, seq_feat: torch.Tensor, seq_time: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        h_stat = self.backbone(x)
        ev = self.ev_proj(seq_feat, seq_time)
        m = seq_mask.unsqueeze(-1).to(ev.dtype)
        h_hist = (ev * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return self.head(self.fusion(h_stat, h_hist))


class SeqTimeAttnRouter(nn.Module):
    """QuoTA-GlobalAttn: Tool-agnostic single-query temporal attention + safe gated residual."""
    def __init__(self, in_dim: int = 28, out_dim: int = 9, hidden: tuple[int, int] = (128, 64),
                 event_dim: int = 439, proj_dim: int = 32):
        super().__init__()
        self.proj_dim = proj_dim
        self.backbone = StatBackbone(in_dim, hidden)
        self.ev_proj = EventProjector(event_dim, proj_dim)
        self.query_proj = nn.Linear(self.backbone.out_dim, proj_dim)
        self.time_bias = nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, 1))
        self.fusion = GatedResidualFusion(self.backbone.out_dim, proj_dim)
        self.head = nn.Linear(self.backbone.out_dim, out_dim)

    def forward(self, x: torch.Tensor, seq_feat: torch.Tensor, seq_time: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        h_stat = self.backbone(x)
        ev = self.ev_proj(seq_feat, seq_time)
        q = self.query_proj(h_stat).unsqueeze(1)
        scores = (q * ev).sum(dim=-1) / math.sqrt(self.proj_dim) + self.time_bias(seq_time).squeeze(-1)
        scores = scores.masked_fill(~seq_mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        h_hist = torch.bmm(attn.unsqueeze(1), ev).squeeze(1)
        return self.head(self.fusion(h_stat, h_hist))


class SeqToolAttnRouter(nn.Module):
    """QuoTA (Main Model): Tool-Conditioned Temporal Cross-Attention + Safe Gated Residual.

    Parameter count for M=9 tools (in_dim=28, event_dim=439, proj_dim=32): 30,043.
    State-dict keys match all locked Movies & TV and Books checkpoints bit-for-bit.
    """
    def __init__(self, in_dim: int = 28, out_dim: int = 9, n_tools: int = 9,
                 hidden: tuple[int, int] = (128, 64), event_dim: int = 439, proj_dim: int = 32):
        super().__init__()
        self.out_dim = out_dim
        self.n_tools = n_tools
        self.proj_dim = proj_dim
        self.backbone = StatBackbone(in_dim, hidden)
        self.ev_proj = EventProjector(event_dim, proj_dim)
        self.tool_queries = nn.Parameter(torch.randn(n_tools, proj_dim) * 0.05)
        self.stat_to_q = nn.Linear(self.backbone.out_dim, proj_dim)
        self.time_bias = nn.Sequential(nn.Linear(2, 8), nn.GELU(), nn.Linear(8, n_tools))
        self.head = nn.Linear(self.backbone.out_dim, out_dim)
        self.tool_out_w = nn.Parameter(torch.randn(n_tools, proj_dim) * 0.05)
        self.tool_gate = nn.Linear(self.backbone.out_dim, n_tools)
        nn.init.zeros_(self.tool_gate.weight)
        nn.init.constant_(self.tool_gate.bias, -2.5)

    def forward(
        self,
        x: torch.Tensor,
        seq_feat: torch.Tensor,
        seq_time: torch.Tensor,
        seq_mask: torch.Tensor,
        return_attn: bool = False,
    ):
        h_stat = self.backbone(x)
        ev = self.ev_proj(seq_feat, seq_time)  # (B, L, D)
        q = self.tool_queries.unsqueeze(0) + self.stat_to_q(h_stat).unsqueeze(1)  # (B, M, D)
        scores = torch.einsum('bkd,bld->bkl', q, ev) / math.sqrt(self.proj_dim)
        scores = scores + self.time_bias(seq_time).transpose(1, 2)
        scores = scores.masked_fill(~seq_mask.unsqueeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1)  # (B, M, L)
        ctx = torch.einsum('bkl,bld->bkd', attn, ev)  # (B, M, D)

        base_logits = self.head(h_stat)
        delta = (ctx * self.tool_out_w.unsqueeze(0)).sum(dim=-1)
        gate = torch.sigmoid(self.tool_gate(h_stat))
        logits = base_logits + gate * delta
        if return_attn:
            return logits, attn, gate
        return logits


# Canonical paper alias
QuoTARouter = SeqToolAttnRouter


# ==============================================================================
# 3. Post-Call Deduplicated Retrieval & Quota-Weighted RRF Evaluation Kernel
# ==============================================================================

@njit(cache=True, parallel=True)
def evaluate_fused_quotas(
    candidates: np.ndarray,
    quotas: np.ndarray,
    weights: np.ndarray,
    targets: np.ndarray,
    popularity: np.ndarray,
):
    """Executes truncated Top-q_{u,m} retrieval, round-robin deduplication refill,
    and Quota-Weighted RRF (k_rrf=60 => 1/(61 + r_0based)), returning per-sample:
      - hits_200: Recall@200 binary indicator
      - ndcg_200: NDCG@200
      - ndcg_10:  NDCG@10
    """
    n = len(targets)
    n_tools = quotas.shape[1]
    max_depth = candidates.shape[2]
    hits_200 = np.zeros(n, np.float64)
    ndcg_200 = np.zeros(n, np.float64)
    ndcg_10 = np.zeros(n, np.float64)

    for s in prange(n):
        lists = candidates[s]
        q = quotas[s]
        w = weights[s]
        selected = np.zeros(200, np.int32)
        present = {0}
        offsets = np.zeros(n_tools, np.int32)
        lengths = np.zeros(n_tools, np.int32)
        size = 0

        for k in range(n_tools):
            for r in range(max_depth):
                if lists[k, r] == 0:
                    break
                lengths[k] += 1
            if q[k] <= 0:
                continue
            take = min(q[k], lengths[k])
            offsets[k] = take
            for r in range(take):
                it = int(lists[k, r])
                if it not in present and size < 200:
                    present.add(it)
                    selected[size] = it
                    size += 1

        while size < 200:
            advanced = False
            for k in range(n_tools):
                if q[k] > 0 and offsets[k] < lengths[k]:
                    it = int(lists[k, offsets[k]])
                    offsets[k] += 1
                    advanced = True
                    if it not in present and size < 200:
                        present.add(it)
                        selected[size] = it
                        size += 1
            if not advanced:
                break

        # Deterministic pop_global (index 3) fallback if active tools exhaust <200 unique items
        if n_tools > 3:
            for r in range(min(200, lengths[3])):
                if size >= 200:
                    break
                it = int(lists[3, r])
                if it not in present:
                    present.add(it)
                    selected[size] = it
                    size += 1

        target = int(targets[s])
        if target <= 0 or target not in present:
            continue

        hits_200[s] = 1.0
        scores = {0: 0.0}
        for k in range(n_tools):
            if q[k] <= 0:
                continue
            wk = float(w[k])
            for r in range(lengths[k]):
                it = int(lists[k, r])
                if it in present:
                    scores[it] = scores.get(it, 0.0) + wk / (61.0 + r)

        tgt_score = scores.get(target, 0.0)
        pos = 1
        for j in range(size):
            it = int(selected[j])
            sc = scores.get(it, 0.0)
            if sc > tgt_score or (
                sc == tgt_score and (
                    popularity[it] > popularity[target]
                    or (popularity[it] == popularity[target] and it < target)
                )
            ):
                pos += 1
        if pos <= 200:
            ndcg_200[s] = 1.0 / math.log2(pos + 1.0)
        if pos <= 10:
            ndcg_10[s] = 1.0 / math.log2(pos + 1.0)

    return hits_200, ndcg_200, ndcg_10


def paired_bootstrap_ci(
    metric_a: np.ndarray,
    metric_b: np.ndarray,
    users: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """User-clustered paired bootstrap 95% confidence interval for (A - B)."""
    diff = np.asarray(metric_a, dtype=np.float64) - np.asarray(metric_b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    if users is None:
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        means = diff[idx].mean(axis=1)
    else:
        uniq, inv = np.unique(users, return_inverse=True)
        user_sums = np.bincount(inv, weights=diff, minlength=len(uniq))
        user_cnts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        u_idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
        means = user_sums[u_idx].sum(axis=1) / np.maximum(user_cnts[u_idx].sum(axis=1), 1.0)
    return {
        'delta_mean': float(diff.mean()),
        'ci95_low': float(np.percentile(means, 2.5)),
        'ci95_high': float(np.percentile(means, 97.5)),
    }
