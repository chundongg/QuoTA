"""Training Script for QuoTA Pre-Call Quota Planner.

Trains QuoTA (`SeqToolAttnRouter`) or its ablation variants (`StatRouter`,
`SeqMeanRouter`, `SeqTimeAttnRouter`) using the Anchored Differentiable
Union-OR Surrogate and early stopping on validation Recall@200.

Usage:
  # 1. Quick self-contained end-to-end training test (no external dataset needed):
  python train.py --smoke_test

  # 2. Train on prepared .npz feature & candidate packs:
  python train.py --data_dir data_packs/movies --out_dir checkpoints/custom_run --arch quota --seed 20261122
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

if os.name == 'nt':
    for _p in (Path(sys.base_prefix), Path(sys.base_prefix) / 'Library' / 'bin'):
        if _p.is_dir():
            os.add_dll_directory(str(_p))

import numpy as np
import torch
import torch.nn.functional as F

from models import (
    QuoTARouter,
    SeqMeanRouter,
    SeqTimeAttnRouter,
    StatRouter,
    anchored_quota_loss,
    evaluate_fused_quotas,
    integer_quota,
    rrf_weights,
)


def build_router(arch: str, n_tools: int = 9, event_dim: int = 439, proj_dim: int = 32):
    if arch == 'quota':
        return QuoTARouter(in_dim=28, out_dim=n_tools, n_tools=n_tools, event_dim=event_dim, proj_dim=proj_dim)
    if arch == 'stat':
        return StatRouter(in_dim=20, out_dim=n_tools)
    if arch == 'mean':
        return SeqMeanRouter(in_dim=28, out_dim=n_tools, event_dim=event_dim, proj_dim=proj_dim)
    if arch == 'global_attn':
        return SeqTimeAttnRouter(in_dim=28, out_dim=n_tools, event_dim=event_dim, proj_dim=proj_dim)
    raise ValueError(f'Unknown router architecture: {arch}')


def load_split_pack(data_dir: Path, split: str, norm: dict, device: str):
    """Loads precomputed feature/sequence/rank pack (`train.npz` or `val.npz`)."""
    with np.load(data_dir / f'{split}.npz') as z:
        p = {k: z[k] for k in z.files}

    f20 = p['features20'].astype(np.float32) if 'features20' in p else p['features'][:, :20].astype(np.float32)
    f28 = np.concatenate([f20, p['drift'].astype(np.float32)], axis=1)
    x20 = (f20 - norm['mean20']) / norm['std20']
    x28 = (f28 - norm['mean28']) / norm['std28']
    st = (p['seq_time'].astype(np.float32) - norm['time_mean']) / norm['time_std']
    st = st * p['seq_mask'][..., None].astype(np.float32)

    out = {
        'raw': p,
        'x20': torch.tensor(x20, dtype=torch.float32, device=device),
        'x28': torch.tensor(x28, dtype=torch.float32, device=device),
        'seq_items': torch.tensor(p['seq_items'].astype(np.int64), device=device),
        'seq_time': torch.tensor(st, dtype=torch.float32, device=device),
        'seq_mask': torch.tensor(p['seq_mask'], dtype=torch.bool, device=device),
    }
    if 'tool_ranks' in p:
        out['ranks'] = torch.tensor(p['tool_ranks'].astype(np.int64), device=device)
    if 'user_weights' in p:
        w = torch.tensor(p['user_weights'], dtype=torch.float32, device=device)
        out['weights'] = w * (len(w) / w.sum().clamp_min(1e-8))
    else:
        out['weights'] = torch.ones(len(f20), dtype=torch.float32, device=device)
    return out


def forward_batch(net, arch: str, split_tensors: dict, item_table: torch.Tensor, idx: torch.Tensor):
    if arch == 'stat':
        return net(split_tensors['x20'][idx])
    seq_feat = item_table[split_tensors['seq_items'][idx]].to(torch.float32)
    return net(
        split_tensors['x28'][idx],
        seq_feat,
        split_tensors['seq_time'][idx],
        split_tensors['seq_mask'][idx],
    )


@torch.inference_mode()
def predict_shares(net, arch: str, split_tensors: dict, item_table: torch.Tensor, batch_size: int = 512) -> np.ndarray:
    net.eval()
    n = split_tensors['x20'].size(0)
    chunks = []
    for lo in range(0, n, batch_size):
        idx = torch.arange(lo, min(lo + batch_size, n), device=split_tensors['x20'].device)
        logits = forward_batch(net, arch, split_tensors, item_table, idx)
        chunks.append(F.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def train_planner(
    data_dir: Path,
    out_dir: Path,
    arch: str = 'quota',
    seed: int = 20261122,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    tau: float = 5.0,
    lambda_anchor: float = 0.0,
    patience: int = 5,
    budget: int = 200,
    device: str = 'cuda',
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    norm = dict(np.load(data_dir / 'normalization.npz'))
    with np.load(data_dir / 'item_event_table.npz') as z:
        item_table = torch.tensor(z['item_feat'], device=device, dtype=torch.float16)
    popularity = np.load(data_dir / 'popularity.npy').astype(np.float32)
    val_candidates = np.load(data_dir / 'val_candidates.npz')['candidates']

    tr = load_split_pack(data_dir, 'train', norm, device)
    va = load_split_pack(data_dir, 'val', norm, device)

    n_tools = tr['ranks'].size(1)
    event_dim = item_table.size(1) + 2
    net = build_router(arch, n_tools=n_tools, event_dim=event_dim).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    print(f'[train] Arch={arch} | Params={n_params:,} | Seed={seed} | Device={device}')

    # Empirical static hit-rate prior p_anchor from training ranks
    hit_rates = ((tr['ranks'] >= 1) & (tr['ranks'] <= budget)).to(torch.float32).mean(dim=0)
    anchor_prior = (hit_rates + 1e-3) / (hit_rates + 1e-3).sum()

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    best_recall = -1.0
    stale = 0
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        net.train()
        perm = rng.permutation(tr['x20'].size(0))
        loss_sum, weight_sum = 0.0, 0.0

        for lo in range(0, len(perm), batch_size):
            idx = torch.tensor(perm[lo:lo + batch_size], device=device)
            logits = forward_batch(net, arch, tr, item_table, idx)
            raw_loss = anchored_quota_loss(
                logits, tr['ranks'][idx],
                anchor_prior=anchor_prior, lambda_anchor=lambda_anchor,
                budget=float(budget), tau=tau,
            )
            wb = tr['weights'][idx]
            loss = (raw_loss * wb).sum() / wb.sum().clamp_min(1e-8)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()

            loss_sum += float(loss.detach()) * float(wb.sum())
            weight_sum += float(wb.sum())

        shares = predict_shares(net, arch, va, item_table)
        quotas = integer_quota(shares, budget=budget)
        weights = rrf_weights(quotas, scheme='log1p')
        hits_200, ndcg_200, ndcg_10 = evaluate_fused_quotas(
            val_candidates, quotas, weights, va['raw']['targets'], popularity
        )

        rec = {
            'epoch': epoch,
            'train_loss': loss_sum / max(weight_sum, 1e-8),
            'val_recall200': float(hits_200.mean()),
            'val_ndcg200': float(ndcg_200.mean()),
            'val_ndcg10': float(ndcg_10.mean()),
            'mean_active_tools': float((quotas > 0).sum(axis=1).mean()),
            'seconds': round(time.perf_counter() - t0, 2),
        }
        history.append(rec)
        print(
            f"  Epoch {epoch:02d} | loss={rec['train_loss']:.4f} | "
            f"val Recall@200={rec['val_recall200']:.4f} | NDCG@200={rec['val_ndcg200']:.4f} ({rec['seconds']}s)"
        )

        if rec['val_recall200'] > best_recall + 1e-12:
            best_recall = rec['val_recall200']
            stale = 0
            torch.save(
                {'model': net.state_dict(), 'arch': arch, 'seed': seed, 'epoch': epoch, 'val_recall200': best_recall},
                out_dir / 'checkpoint_best.pt',
            )
        else:
            stale += 1
            if epoch >= 3 and stale >= patience:
                print(f'[train] Early stopping triggered at epoch {epoch} (best val Recall@200={best_recall:.4f}).')
                break

    summary = {'arch': arch, 'seed': seed, 'parameters': n_params, 'best_val_recall200': best_recall, 'history': history}
    (out_dir / 'training_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def run_smoke_test() -> None:
    print('=== Running Self-Contained QuoTA Training Smoke Test ===')
    rng = np.random.default_rng(42)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / 'data'
        out = Path(tmp) / 'ckpt'
        d.mkdir(parents=True)

        n_items, n_tools, seq_len = 500, 9, 20
        np.savez(d / 'item_event_table.npz', item_feat=rng.standard_normal((n_items, 437)).astype(np.float16))
        np.save(d / 'popularity.npy', rng.uniform(1.0, 100.0, size=n_items).astype(np.float32))
        np.savez(
            d / 'normalization.npz',
            mean20=np.zeros(20, np.float32), std20=np.ones(20, np.float32),
            mean28=np.zeros(28, np.float32), std28=np.ones(28, np.float32),
            time_mean=np.zeros(2, np.float32), time_std=np.ones(2, np.float32),
        )

        for split, n in [('train', 128), ('val', 48)]:
            mask = np.ones((n, seq_len), dtype=bool)
            ranks = rng.integers(1, 350, size=(n, n_tools), dtype=np.int32)
            targets = rng.integers(1, n_items, size=n, dtype=np.int32)
            np.savez(
                d / f'{split}.npz',
                features20=rng.standard_normal((n, 20)).astype(np.float32),
                drift=rng.standard_normal((n, 8)).astype(np.float32),
                seq_items=rng.integers(1, n_items, size=(n, seq_len), dtype=np.int32),
                seq_time=rng.uniform(0.0, 5.0, size=(n, seq_len, 2)).astype(np.float32),
                seq_mask=mask,
                tool_ranks=ranks,
                targets=targets,
                users=np.arange(n, dtype=np.int32),
            )
            if split == 'val':
                cands = rng.integers(1, n_items, size=(n, n_tools, 220), dtype=np.int32)
                for s in range(n):
                    for k in range(n_tools):
                        if ranks[s, k] <= 200:
                            cands[s, k, ranks[s, k] - 1] = targets[s]
                np.savez(d / 'val_candidates.npz', candidates=cands)

        summary = train_planner(d, out, arch='quota', epochs=3, batch_size=64, device=device)
        assert summary['parameters'] == 30_043, f"Expected 30,043 params, got {summary['parameters']}"
        assert (out / 'checkpoint_best.pt').exists()
    print('=== QuoTA Training Smoke Test PASSED (30,043 params verified)! ===')


def main() -> None:
    parser = argparse.ArgumentParser(description='Train QuoTA Pre-Call Quota Planner.')
    parser.add_argument('--smoke_test', action='store_true', help='Run fast synthetic end-to-end training verification.')
    parser.add_argument('--data_dir', type=Path, help='Directory containing train.npz, val.npz, normalization.npz, item_event_table.npz.')
    parser.add_argument('--out_dir', type=Path, default=Path('checkpoints/custom_quota'))
    parser.add_argument('--arch', choices=['quota', 'stat', 'mean', 'global_attn'], default='quota')
    parser.add_argument('--seed', type=int, default=20261122)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--tau', type=float, default=5.0)
    parser.add_argument('--lambda_anchor', type=float, default=0.0)
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    if args.data_dir is None:
        parser.error('Provide --data_dir <path> or run with --smoke_test.')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train_planner(
        args.data_dir, args.out_dir, arch=args.arch, seed=args.seed,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        tau=args.tau, lambda_anchor=args.lambda_anchor, device=device,
    )


if __name__ == '__main__':
    main()
