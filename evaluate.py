"""Evaluation & Checkpoint Verification Script for QuoTA.

Supports three execution modes:
  1. Out-of-the-box verification of all 9 locked Movies & TV, Books, and Yelp checkpoints:
       python evaluate.py --verify_checkpoints
  2. Reproduce exact paper metrics on real precomputed dev / valid / test caches:
       python evaluate.py --exp2_root "D:/研究生/情绪增强推荐系统/exp2" --dataset both --split dev
  3. Evaluate custom `.npz` packs:
       python evaluate.py --data_dir data_packs/movies --split test --checkpoints "checkpoints/movies_quota_s9_seed*.pt"
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import sys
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
    evaluate_fused_quotas,
    integer_quota,
    paired_bootstrap_ci,
    rrf_weights,
)
from train import build_router, load_split_pack, predict_shares

ROOT = Path(__file__).resolve().parent
SEEDS = ['20261122', '20261123', '420917']


def verify_locked_checkpoints() -> None:
    """Verifies SHA-256 hashes, strict architecture loading, budget conservation, and CPU latency."""
    ckpt_dir = ROOT / 'checkpoints'
    manifest = json.loads((ckpt_dir / 'sha256_manifest.json').read_text(encoding='utf-8'))

    print('=== 1. Verifying Locked QuoTA Checkpoints (SHA-256 & Strict Architecture Match) ===')
    rng = np.random.default_rng(20261130)
    x_dummy = torch.tensor(rng.standard_normal((64, 28)), dtype=torch.float32)
    sf_dummy = torch.tensor(rng.standard_normal((64, 20, 437)), dtype=torch.float32)
    st_dummy = torch.tensor(rng.uniform(0.0, 3.0, size=(64, 20, 2)), dtype=torch.float32)
    sm_dummy = torch.ones((64, 20), dtype=torch.bool)

    model = QuoTARouter(in_dim=28, out_dim=9, n_tools=9, event_dim=439, proj_dim=32).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 30_043, f'Expected 30,043 parameters, got {n_params}'

    for fname, expected_sha in manifest.items():
        fpath = ckpt_dir / fname
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f'SHA-256 mismatch for {fname}'

        ckpt = torch.load(fpath, map_location='cpu', weights_only=False)
        state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)

        with torch.inference_mode():
            logits, attn, gate = model(x_dummy, sf_dummy, st_dummy, sm_dummy, return_attn=True)
            shares = F.softmax(logits, dim=-1).numpy()
            quotas = integer_quota(shares, budget=200)

        assert quotas.shape == (64, 9) and np.all(quotas.sum(axis=1) == 200)
        assert np.allclose(attn.sum(dim=-1).numpy(), 1.0, atol=1e-5)
        print(
            f'  [OK] {fname:34s} | SHA256={actual_sha[:12]}... | '
            f'epoch={ckpt.get("epoch", "-"):2} | mean_gate={float(gate.mean()):.3f} | '
            f'active_tools={float((quotas > 0).sum(1).mean()):.2f}'
        )

    print('\n=== 2. Benchmarking QuoTA Planner CPU Inference Latency ===')
    x1, sf1, st1, sm1 = x_dummy[:1], sf_dummy[:1], st_dummy[:1], sm_dummy[:1]
    with torch.inference_mode():
        for _ in range(20):
            _ = model(x1, sf1, st1, sm1)
        t0 = time.perf_counter()
        iters = 200
        for _ in range(iters):
            logits = model(x1, sf1, st1, sm1)
            _ = integer_quota(F.softmax(logits, dim=-1).numpy(), budget=200)
        ms_per_req = (time.perf_counter() - t0) * 1000.0 / iters

        xb, sfb, stb, smb = x_dummy.repeat(4, 1), sf_dummy.repeat(4, 1, 1), st_dummy.repeat(4, 1, 1), sm_dummy.repeat(4, 1)
        for _ in range(10):
            _ = model(xb, sfb, stb, smb)
        t1 = time.perf_counter()
        b_iters = 50
        for _ in range(b_iters):
            _ = model(xb, sfb, stb, smb)
        qps = (256 * b_iters) / max(time.perf_counter() - t1, 1e-9)

    print(f'  Parameters: {n_params:,} | Single-Query CPU Latency: {ms_per_req:.2f} ms/req | Batch-256 Throughput: {qps:,.0f} QPS')
    print(f'=== All {len(manifest)} Locked QuoTA Checkpoints Verified Successfully! ===')


def evaluate_exp2_benchmark(exp2_root: Path, dataset: str = 'both', split: str = 'dev') -> None:
    """Evaluates locked QuoTA checkpoints directly on real Movies & TV and/or Books splits."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cuda.matmul.allow_tf32 = False
    domains = ['movies', 'books'] if dataset == 'both' else [dataset]

    for dom in domains:
        norm = dict(np.load(ROOT / f'checkpoints/{dom}_norm.npz'))
        if dom == 'movies':
            with np.load(exp2_root / 'artifacts/Gemini_router_arch_v1/cache/item_event_table_f16.npz') as z:
                item_table = torch.tensor(z['item_feat'], device=device, dtype=torch.float16)
            pop = np.load(exp2_root / 'artifacts/nine_tool_check_v1/data.npz')['popularity'].astype(np.float32)
            if split in ('dev', 'valid'):
                fn = 'dev_Dfull' if split == 'dev' else 'official_valid'
                with np.load(exp2_root / f'artifacts/router_formal_v1/caches/{fn}.npz') as z:
                    f20, tgts, users = z['features'][:, :20].astype(np.float32), z['targets'], z['users']
                with np.load(exp2_root / f'artifacts/Gemini_router_arch_v1/cache/{split}_drift_seq.npz') as dz:
                    drift, si, st, sm = dz['drift'].astype(np.float32), dz['seq_items'].astype(np.int64), dz['seq_time'].astype(np.float32), dz['seq_mask']
                c_folder = exp2_root / 'artifacts/router_allocation_v1/candidates' / split
                can = np.concatenate([np.load(f)['candidates'] for f in sorted(c_folder.glob('*.npz'))], axis=0)
            elif split == 'test':
                with np.load(exp2_root / 'artifacts/router_formal_v1/caches/official_test.npz') as z:
                    f20, tgts, users = z['features'][:, :20].astype(np.float32), z['targets'], z['users']
                with np.load(exp2_root / 'artifacts/Gemini_final_blind_test_v1/official_test_cache/official_test_drift_seq.npz') as dz:
                    drift, si, st, sm = dz['drift'].astype(np.float32), dz['seq_items'].astype(np.int64), dz['seq_time'].astype(np.float32), dz['seq_mask']
                can = np.load(exp2_root / 'artifacts/Gemini_final_blind_test_v1/official_test_cache/official_test_candidates.npz')['candidates']
            else:
                raise ValueError(f'Unsupported split: {split}')
        else:
            with np.load(exp2_root / 'artifacts/Gemini_books_v1/cache/item_event_table_f16.npz') as z:
                item_table = torch.tensor(z['item_feat'], device=device, dtype=torch.float16)
            pop = np.load(exp2_root / 'artifacts/Gemini_books_v1/data/base_arrays.npz')['popularity'].astype(np.float32)
            with np.load(exp2_root / f'artifacts/Gemini_books_v1/cache/{split}_pack.npz') as z:
                f20, drift = z['features20'].astype(np.float32), z['drift'].astype(np.float32)
                si, st, sm = z['seq_items'].astype(np.int64), z['seq_time'].astype(np.float32), z['seq_mask']
                tgts, users = z['targets'], z['users']
            can = np.load(exp2_root / f'artifacts/Gemini_books_v1/cache/{split}_candidates.npz')['candidates']

        x28 = torch.tensor((np.concatenate([f20, drift], axis=1) - norm['mean28']) / norm['std28'], dtype=torch.float32, device=device)
        st_n = torch.tensor(((st - norm['time_mean']) / norm['time_std']) * sm[..., None].astype(np.float32), dtype=torch.float32, device=device)
        sit, smt = torch.tensor(si, device=device), torch.tensor(sm, dtype=torch.bool, device=device)

        # Uniform baseline
        unif_q = integer_quota(np.full((len(tgts), 9), 1.0 / 9.0), 200)
        uh200, _, un10 = evaluate_fused_quotas(can, unif_q, rrf_weights(unif_q, 'equal'), tgts, pop)

        print(f'\n=== {dom.upper()} [{split}] (N={len(tgts):,}) ===')
        print(f'  Uniform     | Recall@200={uh200.mean():.4%} | NDCG@10={un10.mean():.5f}')

        shares_list, r_seeds, n10_seeds, hits_seeds = [], [], [], []
        for s in SEEDS:
            net = QuoTARouter(28, 9, 9, event_dim=439, proj_dim=32).to(device).eval()
            ck = torch.load(ROOT / f'checkpoints/{dom}_quota_s9_seed{s}.pt', map_location=device, weights_only=False)
            net.load_state_dict(ck['model'], strict=True)
            outs = []
            with torch.inference_mode():
                for lo in range(0, len(tgts), 512):
                    hi = min(lo + 512, len(tgts))
                    outs.append(F.softmax(net(x28[lo:hi], item_table[sit[lo:hi]].float(), st_n[lo:hi], smt[lo:hi]), dim=-1).cpu().numpy())
            sh = np.concatenate(outs, axis=0)
            shares_list.append(sh)
            q = integer_quota(sh, 200)
            h200, _, n10 = evaluate_fused_quotas(can, q, rrf_weights(q, 'log1p'), tgts, pop)
            hits_seeds.append(h200)
            r_seeds.append(float(h200.mean()))
            n10_seeds.append(float(n10.mean()))
            print(f'  QuoTA ({s}) | Recall@200={h200.mean():.4%} | NDCG@10={n10.mean():.5f} | active_tools={(q > 0).sum(1).mean():.2f}')

        ens_q = integer_quota(np.mean(shares_list, axis=0), 200)
        eh200, _, en10 = evaluate_fused_quotas(can, ens_q, rrf_weights(ens_q, 'log1p'), tgts, pop)
        ci = paired_bootstrap_ci(np.mean(hits_seeds, axis=0), uh200, users=users, n_boot=2000, seed=20261122)
        print(f'  QuoTA Mean  | Recall@200={np.mean(r_seeds):.4%} ± {np.std(r_seeds, ddof=1):.4%} | NDCG@10={np.mean(n10_seeds):.5f}')
        print(f'  QuoTA Ens   | Recall@200={eh200.mean():.4%} | NDCG@10={en10.mean():.5f}')
        print(f'  vs Uniform  | ΔRecall@200={ci["delta_mean"] * 100:+.2f}pp [95% CI: {ci["ci95_low"] * 100:+.2f}, {ci["ci95_high"] * 100:+.2f}]')


def evaluate_pack(
    data_dir: Path,
    ckpt_paths: list[Path],
    norm_path: Path | None = None,
    split: str = 'test',
    arch: str = 'quota',
    budget: int = 200,
) -> dict:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    norm_file = norm_path or (data_dir / 'normalization.npz')
    norm = dict(np.load(norm_file))
    with np.load(data_dir / 'item_event_table.npz') as z:
        item_table = torch.tensor(z['item_feat'], device=device, dtype=torch.float16)
    popularity = np.load(data_dir / 'popularity.npy').astype(np.float32)
    candidates = np.load(data_dir / f'{split}_candidates.npz')['candidates']
    sp = load_split_pack(data_dir, split, norm, device)
    targets = sp['raw']['targets']
    users = sp['raw'].get('users', None)

    n_tools = candidates.shape[1]
    event_dim = item_table.size(1) + 2

    eq_quotas = integer_quota(np.full((len(targets), n_tools), 1.0 / n_tools), budget=budget)
    eq_hits, _, eq_ndcg10 = evaluate_fused_quotas(
        candidates, eq_quotas, rrf_weights(eq_quotas, 'equal'), targets, popularity
    )
    print(f'[Uniform] Recall@200={eq_hits.mean():.4%} | NDCG@10={eq_ndcg10.mean():.5f}')

    seed_hits, seed_ndcg10, shares_all = [], [], []
    for cp in ckpt_paths:
        net = build_router(arch, n_tools=n_tools, event_dim=event_dim).to(device)
        ckpt = torch.load(cp, map_location=device, weights_only=False)
        state_dict = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
        net.load_state_dict(state_dict, strict=True)

        shares = predict_shares(net, arch, sp, item_table)
        shares_all.append(shares)
        quotas = integer_quota(shares, budget=budget)
        h200, _, n10 = evaluate_fused_quotas(
            candidates, quotas, rrf_weights(quotas, 'log1p'), targets, popularity
        )
        seed_hits.append(h200)
        seed_ndcg10.append(n10)
        print(f'[{cp.name}] Recall@200={h200.mean():.4%} | NDCG@10={n10.mean():.5f}')

    ens_q = integer_quota(np.mean(shares_all, axis=0), budget=budget)
    ens_hits, _, ens_n10 = evaluate_fused_quotas(
        candidates, ens_q, rrf_weights(ens_q, 'log1p'), targets, popularity
    )
    mean_hits = np.mean(seed_hits, axis=0)
    ci = paired_bootstrap_ci(mean_hits, eq_hits, users=users)
    return {
        'split': split,
        'uniform_recall200': float(eq_hits.mean()),
        'quota_seed_mean_recall200': float(mean_hits.mean()),
        'quota_ensemble_recall200': float(ens_hits.mean()),
        'quota_seed_mean_ndcg10': float(np.mean(seed_ndcg10)),
        'quota_ensemble_ndcg10': float(ens_n10.mean()),
        'quota_vs_uniform_recall200_ci95': ci,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Evaluate QuoTA Pre-Call Quota Planner.')
    parser.add_argument('--verify_checkpoints', action='store_true', help='Verify all shipped locked QuoTA checkpoints & benchmark latency.')
    parser.add_argument('--exp2_root', type=Path, default=None, help='Path to full experiment root to evaluate real dev/valid/test caches.')
    parser.add_argument('--dataset', choices=['movies', 'books', 'both'], default='both')
    parser.add_argument('--data_dir', type=Path, default=None, help='Directory containing standalone <split>.npz and <split>_candidates.npz.')
    parser.add_argument('--norm_path', type=Path, default=None)
    parser.add_argument('--split', default='dev', help='Split name to evaluate (dev, valid, or test).')
    parser.add_argument('--arch', choices=['quota', 'stat', 'mean', 'global_attn'], default='quota')
    parser.add_argument('--checkpoints', nargs='+', default=[])
    args = parser.parse_args()

    if args.verify_checkpoints:
        verify_locked_checkpoints()
        return

    if args.exp2_root is not None:
        evaluate_exp2_benchmark(args.exp2_root, dataset=args.dataset, split=args.split)
        return

    if args.data_dir is None or not args.checkpoints:
        parser.error('Provide --exp2_root, or (--data_dir and --checkpoints), or --verify_checkpoints.')

    expanded: list[Path] = []
    for pat in args.checkpoints:
        matches = sorted(glob.glob(pat))
        expanded.extend(Path(m) for m in (matches if matches else [pat]))
    evaluate_pack(args.data_dir, expanded, norm_path=args.norm_path, split=args.split, arch=args.arch)


if __name__ == '__main__':
    main()
