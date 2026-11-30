"""Frozen 9-Channel Heterogeneous Recall Pool for QuoTA.

Implements all 9 recall channels strictly fitted on pre-cutoff interactions:
  0. itemcf_long      (Cosine ItemCF over long user window L=50)
  1. bpr_mf           (Bayesian Personalized Ranking Matrix Factorization)
  2. sasrec           (Causal Self-Attention Sequential Recommendation)
  3. pop_global       (Cumulative pre-cutoff popularity)
  4. pop_recent       (Time-windowed / decayed recent popularity)
  5. semantic_long    (Dense text-embedding retrieval over long window L=50)
  6. semantic_recent  (Dense text-embedding retrieval over recent window L=5)
  7. itemcf_recent    (Cosine ItemCF over recent window L=5)
  8. pop_category     (User category-affinity weighted popularity)
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from torch import nn

NAMES = [
    'itemcf_long',
    'bpr_mf',
    'sasrec',
    'pop_global',
    'pop_recent',
    'semantic_long',
    'semantic_recent',
    'itemcf_recent',
    'pop_category',
]


# ==============================================================================
# 1. Neural Recall Backbones (BPR-MF & Causal SASRec)
# ==============================================================================

class MatrixFactorization(nn.Module):
    """Pre-cutoff BPR Matrix Factorization recall model."""
    def __init__(self, users: int, items: int, dimension: int = 64):
        super().__init__()
        self.user = nn.Embedding(users, dimension)
        self.item = nn.Embedding(items, dimension, padding_idx=0)
        nn.init.normal_(self.user.weight, std=0.05)
        nn.init.normal_(self.item.weight, std=0.05)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def scores(self, users: torch.Tensor) -> torch.Tensor:
        return self.user(users) @ self.item.weight.T


class SASRec(nn.Module):
    """Pre-cutoff Causal Transformer sequential recall model."""
    def __init__(self, items: int, dimension: int = 64, maxlen: int = 50,
                 heads: int = 2, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.maxlen = maxlen
        self.item = nn.Embedding(items, dimension, padding_idx=0)
        self.position = nn.Embedding(maxlen, dimension)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            dimension, heads, dimension * 4, dropout,
            batch_first=True, norm_first=True, activation='gelu',
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dimension)
        nn.init.normal_(self.item.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        h = self.dropout(self.item(tokens) * math.sqrt(self.item.embedding_dim) + self.position(pos))
        padding = pos.unsqueeze(0) >= lengths.unsqueeze(1)
        causal = torch.triu(
            torch.ones(tokens.shape[1], tokens.shape[1], device=tokens.device, dtype=torch.bool),
            diagonal=1,
        )
        h = self.encoder(h, mask=causal, src_key_padding_mask=padding)
        return self.norm(h)

    def scores(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self(tokens, lengths)
        h = h[torch.arange(len(tokens), device=tokens.device), lengths - 1]
        return h @ self.item.weight.T


def encode_history(histories: list[list[int]], maxlen: int, device: str | torch.device):
    """Right-padded history tensor builder preventing all-masked causal rows."""
    lengths = [max(1, min(len([x for x in h if x]), maxlen)) for h in histories]
    x = np.zeros((len(histories), maxlen), dtype=np.int64)
    for j, h in enumerate(histories):
        valid = [i for i in h if i][-maxlen:]
        x[j, :len(valid)] = valid
    return torch.as_tensor(x, device=device), torch.tensor(lengths, device=device)


# ==============================================================================
# 2. Deterministic Tie-Breaking, ItemCF Graph Builder, & Negative Sampling
# ==============================================================================

def stable_hash(value) -> int:
    return int.from_bytes(hashlib.blake2b(str(value).encode(), digest_size=8).digest(), 'big')


def window(history: list[int], length: int) -> list[int]:
    return history[-length:]


def topk(scores: np.ndarray, depth: int, ties: np.ndarray) -> np.ndarray:
    ids = np.flatnonzero(np.isfinite(scores))
    if len(ids) > depth:
        boundary = np.partition(scores[ids], len(ids) - depth)[len(ids) - depth]
        better = ids[scores[ids] > boundary]
        equal = ids[scores[ids] == boundary]
        equal = equal[np.argsort(ties[equal], kind='stable')[:depth - len(better)]]
        ids = np.r_[better, equal]
    return ids[np.lexsort((ids, ties[ids], -scores[ids]))].astype(np.int32)


def known_negatives(users, matrix, known_ids, rng):
    """Samples unseen negatives strictly from the pre-cutoff catalog."""
    users = np.asarray(users)
    neg = rng.choice(known_ids, size=len(users))
    for _ in range(100):
        bad = np.asarray(matrix[users, neg]).ravel() > 0
        if not bad.any():
            return neg
        neg[bad] = rng.choice(known_ids, size=int(bad.sum()))
    raise RuntimeError('Could not sample unseen pre-cutoff items')


def build_cf(matrix: sparse.csr_matrix, neighbors: int, ties: np.ndarray) -> sparse.csr_matrix:
    """Chunked sparse cosine ItemCF builder with deterministic tie pruning."""
    counts = np.asarray(matrix.sum(0)).ravel()
    pieces = []
    start = time.perf_counter()
    for lo in range(0, matrix.shape[1], 256):
        hi = min(lo + 256, matrix.shape[1])
        block = (matrix[:, lo:hi].T @ matrix).tocsr()
        rr, cc, vv = [], [], []
        for j in range(hi - lo):
            a, b = block.indptr[j:j + 2]
            ids, values = block.indices[a:b], block.data[a:b]
            keep = (ids != lo + j) & (ids != 0)
            ids, values = ids[keep], values[keep]
            values = values / np.sqrt(np.maximum(counts[lo + j] * counts[ids], 1))
            if len(ids) > neighbors:
                threshold = np.partition(values, len(ids) - neighbors)[len(ids) - neighbors]
                above = np.flatnonzero(values > threshold)
                equal = np.flatnonzero(values == threshold)
                chosen = np.r_[above, equal[np.argsort(ties[ids[equal]], kind='stable')[:neighbors - len(above)]]]
            else:
                chosen = np.arange(len(ids))
            rr.extend([j] * len(chosen))
            cc.extend(ids[chosen])
            vv.extend(values[chosen])
        pieces.append(sparse.csr_matrix((vv, (rr, cc)), shape=(hi - lo, matrix.shape[1]), dtype=np.float32))
        if lo % 10240 == 0 and matrix.shape[1] > 2048:
            print(f'ItemCF {hi:,}/{matrix.shape[1]:,}; {time.perf_counter() - start:.1f}s', flush=True)
    return sparse.vstack(pieces, format='csr')


# ==============================================================================
# 3. Unified 9-Tool Retrieval Pool
# ==============================================================================

class Pool:
    """Unified 9-tool candidate retrieval pool with strict catalog & seen-history filtering."""

    def __init__(self, out: str | Path, c: dict, load_semantic: bool = True):
        self.c = c
        self.out = Path(out)
        self.device = c['device']
        mapping = json.loads((self.out / 'mapping.json').read_text(encoding='utf-8'))
        self.items = mapping['items']
        self.users = mapping['users']

        with np.load(self.out / 'data.npz', allow_pickle=False) as a:
            self.known = a['known']
            self.pop = a['popularity']
            self.recent = a['recent_popularity']

        policy = c.get('catalog_policy', 'frozen_interactions')
        if policy not in ('frozen_interactions', 'first_observed_train_strict'):
            raise ValueError(f'Unknown catalog policy: {policy}')
        if policy == 'first_observed_train_strict':
            self.first_seen = np.load(c['catalog_availability_path'], allow_pickle=False)

        self.ties = np.asarray([stable_hash(f'item-tie:{c["seed"]}:{x}') for x in self.items], np.uint64)
        self.cf = sparse.load_npz(self.out / 'itemcf.npz')
        self.category = sparse.load_npz(self.out / 'category.npz')
        joint = self.category.multiply(self.pop[:, None]).tocsr()
        denom = np.asarray(joint.sum(0)).ravel()
        self.category_item = joint.multiply(1.0 / np.maximum(denom, 1.0)).tocsr()

        self.mf = MatrixFactorization(len(self.users), len(self.items), c['dimension']).to(self.device)
        self.mf.load_state_dict(torch.load(self.out / 'mf.pt', weights_only=True, map_location=self.device))
        self.mf.eval()

        self.sas = SASRec(len(self.items), c['dimension'], c['long_window'], 2, 2, 0.2).to(self.device)
        self.sas.load_state_dict(torch.load(self.out / 'sasrec.pt', weights_only=True, map_location=self.device))
        self.sas.eval()

        if load_semantic:
            self.vectors = np.load(self.out / 'text_vectors.npy', mmap_mode='r')
            self.text_valid = np.load(self.out / 'text_valid.npy')
            self.vectors_gpu = torch.tensor(np.asarray(self.vectors), device=self.device)

    def catalog_mask(self, state: dict) -> np.ndarray:
        if self.c.get('catalog_policy', 'frozen_interactions') == 'frozen_interactions':
            return self.known.copy()
        mask = self.first_seen < int(state['timestamp'])
        mask[0] = False
        return mask

    def candidate_mask(self, name: str, state: dict) -> np.ndarray:
        mask = self.catalog_mask(state)
        if name not in ('semantic_long', 'semantic_recent', 'pop_category'):
            mask &= self.known
        return mask

    @torch.inference_mode()
    def score(self, name: str, states: list[dict]):
        fixed = self.c.get('evaluation_batch_size', len(states))
        if 0 < len(states) < fixed:
            scores, status = self.score(name, states + [states[-1]] * (fixed - len(states)))
            return scores[:len(states)], status[:len(states)]

        n, m = len(states), len(self.items)
        status = ['OK'] * n

        if name in ('itemcf_long', 'itemcf_recent'):
            rows, cols, vals = [], [], []
            wlen = self.c['recent_window'] if name.endswith('recent') else self.c['long_window']
            for j, s in enumerate(states):
                h = [i for i in window(s['history'], wlen) if self.known[i]]
                if not h:
                    status[j] = 'NO_USABLE_HISTORY'
                for i in h:
                    rows.append(j)
                    cols.append(i)
                    vals.append(1.0 / len(h))
            mat = sparse.csr_matrix((vals, (rows, cols)), shape=(n, m), dtype=np.float32)
            scores = (mat @ self.cf).toarray()
            scores[scores <= 0] = -np.inf

        elif name == 'bpr_mf':
            ids = [s['user'] for s in states]
            for j, u in enumerate(ids):
                if u < 0 or u >= len(self.users):
                    status[j] = 'UNKNOWN_USER'
            safe_ids = [u if 0 <= u < len(self.users) else 0 for u in ids]
            scores = self.mf.scores(torch.tensor(safe_ids, device=self.device)).cpu().numpy()

        elif name == 'sasrec':
            histories = []
            for j, s in enumerate(states):
                h = [i for i in window(s['history'], self.c['long_window']) if self.known[i]]
                if not h:
                    status[j] = 'NO_USABLE_HISTORY'
                histories.append(h)
            tokens, lengths = encode_history(histories, self.c['long_window'], self.device)
            scores = self.sas.scores(tokens, lengths).cpu().numpy()

        elif name in ('pop_global', 'pop_recent'):
            p = self.pop if name == 'pop_global' else self.recent
            scores = np.broadcast_to(p, (n, m)).copy()
            scores[scores <= 0] = -np.inf

        elif name == 'pop_category':
            queries = []
            for j, s in enumerate(states):
                h = window(s['history'], self.c['long_window'])
                q = np.asarray(self.category[h].sum(0)).ravel() if h else np.zeros(self.category.shape[1], np.float32)
                if q.sum() == 0:
                    status[j] = 'NO_CATEGORY'
                queries.append(q / max(float(q.sum()), 1.0))
            scores = np.asarray(self.category_item @ np.stack(queries).T).T
            scores[scores <= 0] = -np.inf

        elif name in ('semantic_long', 'semantic_recent'):
            queries = []
            wlen = self.c['recent_window'] if name.endswith('recent') else self.c['long_window']
            for j, s in enumerate(states):
                h = [i for i in window(s['history'], wlen) if self.text_valid[i]]
                q = np.asarray(self.vectors[h]).mean(0) if h else np.zeros(self.vectors.shape[1], np.float32)
                norm = float(np.linalg.norm(q))
                if norm < 1e-8:
                    status[j] = 'NO_TEXT'
                queries.append(q / max(norm, 1e-8))
            scores = (torch.tensor(np.stack(queries), device=self.device) @ self.vectors_gpu.T).cpu().numpy()
            scores[:, ~self.text_valid] = -np.inf

        else:
            raise ValueError(f'Unknown recall tool: {name}')

        scores = np.asarray(scores, dtype=np.float32)
        if np.isnan(scores).any() or np.isposinf(scores).any():
            raise RuntimeError(f'Invalid scores from {name}')
        for j, s in enumerate(states):
            scores[j, ~self.candidate_mask(name, s)] = -np.inf
            scores[j, s['history']] = -np.inf
            scores[j, 0] = -np.inf
            if status[j] != 'OK':
                scores[j, :] = -np.inf
            elif not np.isfinite(scores[j]).any():
                status[j] = 'EMPTY'
        return scores, status

    def retrieve(self, name: str, states: list[dict], depth: int = 200):
        """Retrieves truncated Top-`depth` deduplicated candidates per user."""
        scores, status = self.score(name, states)
        lists = [topk(s, depth, self.ties) for s in scores]
        status = ['PARTIAL' if st == 'OK' and len(v) < depth else st for st, v in zip(status, lists)]
        return lists, status
