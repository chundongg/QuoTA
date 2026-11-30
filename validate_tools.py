"""9-Tool Fitting & Protocol Validation Script for QuoTA.

Supports two execution modes:
  1. Quick self-contained protocol verification (no raw dataset required):
       python validate_tools.py --smoke_test
     Builds a miniature temporal interaction graph, fits all 9 tools, and verifies:
       - Pre-cutoff catalog boundary masking
       - Seen-history item exclusion & zero-duplicate Top-K lists
       - Exact prefix consistency between Top-200 and Top-600 truncated queries
  2. Full dataset fitting & screening on Amazon Reviews 2023:
       python validate_tools.py --stage all --config configs/nine_tool_check.json
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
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
from scipy import sparse
import torch
from torch.nn import functional as F

from nine_tools import (
    NAMES,
    MatrixFactorization,
    Pool,
    SASRec,
    build_cf,
    encode_history,
    known_negatives,
    stable_hash,
)

ROOT = Path(__file__).resolve().parent


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _intern_series(values, lookup: dict[str, int]) -> np.ndarray:
    import pandas as pd
    codes, unique = pd.factorize(values, sort=False)
    if np.any(codes < 0):
        raise ValueError('Missing identifier in CSV split')
    mapping = np.empty(len(unique), dtype=np.int32)
    for j, value in enumerate(unique):
        if not value:
            raise ValueError('Empty identifier')
        if value not in lookup:
            lookup[value] = len(lookup)
        mapping[j] = lookup[value]
    return mapping[codes]


# ==============================================================================
# Full Dataset Stages (prepare -> train -> encode -> evaluate)
# ==============================================================================

def stage_prepare(c: dict, out_dir: Path) -> None:
    import pandas as pd
    if (out_dir / 'prepared.json').exists():
        print('[prepare] Already prepared, skipping.')
        return

    users: dict[str, int] = {}
    items: dict[str, int] = {'<PAD>': 0}
    uu, ii, tt = [], [], []
    train_csv = ROOT / 'dataset' / 'Movies_and_TV.train.csv'
    if not train_csv.exists():
        raise FileNotFoundError(
            f'Missing {train_csv}. Place Amazon Reviews 2023 CSV/metadata in dataset/ or run --smoke_test.'
        )

    for chunk in pd.read_csv(
        train_csv,
        usecols=['user_id', 'parent_asin', 'timestamp'],
        dtype={'user_id': str, 'parent_asin': str, 'timestamp': 'int64'},
        chunksize=150_000,
    ):
        uu.append(_intern_series(chunk.user_id, users))
        ii.append(_intern_series(chunk.parent_asin, items))
        tt.append(chunk.timestamp.to_numpy(copy=True))

    u, i, t = np.concatenate(uu), np.concatenate(ii), np.concatenate(tt)
    order = np.lexsort((np.arange(len(u)), t, u))
    su, si, st = u[order], i[order], t[order]
    offsets = np.r_[0, np.cumsum(np.bincount(su, minlength=len(users)))]

    cutoff = int(datetime.fromisoformat(c['cutoff_utc']).timestamp() * 1000)
    pre = st < cutoff
    fitu, fiti, fitt = su[pre], si[pre], st[pre]
    cnt = np.bincount(fitu, minlength=len(users))
    post = np.diff(offsets) - cnt
    fitoffs = np.r_[0, np.cumsum(cnt)]

    known = np.zeros(len(items), dtype=bool)
    known[fiti] = True
    known[0] = False
    pop = np.bincount(fiti, minlength=len(items)).astype(np.float32)
    recent = np.bincount(
        fiti[fitt >= cutoff - c['recent_popularity_days'] * 86_400_000],
        minlength=len(items),
    ).astype(np.float32)

    eligible = np.flatnonzero((cnt >= c['min_pre_events']) & (post >= c['min_post_events']))
    unames, inames = list(users), list(items)
    chosen = sorted(eligible, key=lambda x: stable_hash(f'{c["seed"]}:{unames[x]}'))[:c['selected_users']]
    selected = sorted(chosen, key=lambda x: stable_hash(f'router-split:{c["seed"]}:{unames[x]}'))
    dev = selected[:round(len(selected) * c['development_fraction'])]

    tasks = []
    for uid in dev:
        end = offsets[uid + 1] - 1
        hist = si[offsets[uid]:end].tolist()
        tasks.append({'user': int(uid), 'history': hist, 'target': int(si[end]), 'timestamp': int(st[end])})

    np.savez_compressed(
        out_dir / 'data.npz',
        fit_users=fitu, fit_items=fiti, fit_timestamps=fitt, fit_offsets=fitoffs,
        known=known, popularity=pop, recent_popularity=recent,
    )
    save_json(out_dir / 'mapping.json', {'users': unames, 'items': inames})
    save_json(out_dir / 'development_tasks.json', tasks)

    rr, cc, vv, cats = [], [], [], {}
    metadata = ROOT / 'dataset/processed/metadata_v1/benchmark_items.jsonl'
    with metadata.open(encoding='utf-8') as f, (out_dir / 'text_inputs.jsonl').open('w', encoding='utf-8') as out_f:
        for raw in f:
            r = json.loads(raw)
            idx = items.get(r['parent_asin'])
            if idx is None:
                continue
            labels = r['category_labels']
            for label in labels:
                if label not in cats:
                    cats[label] = len(cats)
                rr.append(idx)
                cc.append(cats[label])
                vv.append(1.0 / len(labels))
            if r['availability']['semantic']:
                out_f.write(json.dumps({
                    'item': idx, 'title': r['title'], 'description': r['description'],
                    'genres': labels, 'directors': r['directors'], 'actors': r['actors'],
                }, ensure_ascii=False) + '\n')

    mat = sparse.csr_matrix((vv, (rr, cc)), shape=(len(items), max(len(cats), 1)), dtype=np.float32)
    sparse.save_npz(out_dir / 'category.npz', mat)
    save_json(out_dir / 'prepared.json', {
        'cutoff_utc': c['cutoff_utc'],
        'tool_fit_events': int(len(fiti)),
        'catalog_items': int(known.sum()),
        'development_tasks': len(tasks),
    })


def stage_train(c: dict, out_dir: Path) -> None:
    a = np.load(out_dir / 'data.npz')
    mapping = read_json(out_dir / 'mapping.json')
    m, nu = len(mapping['items']), len(mapping['users'])
    u, i, offsets = a['fit_users'], a['fit_items'], a['fit_offsets']
    matrix = sparse.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(nu, m))
    matrix.data[:] = 1.0

    if not (out_dir / 'itemcf.npz').exists():
        ties = np.asarray([stable_hash(f'item-tie:{c["seed"]}:{s}') for s in mapping['items']], np.uint64)
        sparse.save_npz(out_dir / 'itemcf.npz', build_cf(matrix, c['itemcf_neighbors'], ties))

    known_ids = np.flatnonzero(a['known'])
    device = c['device']
    rng = np.random.default_rng(c['seed'])

    if not (out_dir / 'mf.pt').exists():
        model = MatrixFactorization(nu, m, c['dimension']).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=c['learning_rate'])
        for epoch in range(c['mf_epochs']):
            perm = rng.permutation(len(i))
            loss_sum = 0.0
            for begin in range(0, len(perm), c['mf_batch_size']):
                ix = perm[begin:begin + c['mf_batch_size']]
                un, pn = u[ix], i[ix]
                neg = known_negatives(un, matrix, known_ids, rng)
                uv = model.user(torch.as_tensor(un, device=device))
                pv = model.item(torch.as_tensor(pn, device=device))
                nv = model.item(torch.as_tensor(neg, device=device))
                loss = F.softplus((uv * nv).sum(-1) - (uv * pv).sum(-1)).mean()
                loss = loss + c['regularization'] * (uv.square().mean() + pv.square().mean() + nv.square().mean())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                loss_sum += float(loss.detach()) * len(ix)
            print(f'[train] BPR-MF epoch {epoch + 1}/{c["mf_epochs"]}: loss={loss_sum / len(i):.5f}')
        torch.save(model.cpu().state_dict(), out_dir / 'mf.pt')

    if not (out_dir / 'sasrec.pt').exists():
        model = SASRec(m, c['dimension'], c['long_window'], 2, 2, 0.2).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=c['learning_rate'])
        eligible = np.flatnonzero(np.diff(offsets) >= 2)
        for epoch in range(c['sasrec_epochs']):
            perm = rng.permutation(eligible)
            loss_sum, n_tok = 0.0, 0
            model.train()
            for begin in range(0, len(perm), c['sasrec_batch_size']):
                batch = perm[begin:begin + c['sasrec_batch_size']]
                histories, targets = [], []
                for uid in batch:
                    seq = i[offsets[uid]:offsets[uid + 1]]
                    end = int(rng.integers(c['long_window'] + 1, len(seq) + 1)) if len(seq) > c['long_window'] + 1 else len(seq)
                    seq = seq[max(0, end - c['long_window'] - 1):end]
                    histories.append(seq[:-1].tolist())
                    targets.append(seq[1:])
                x, lengths = encode_history(histories, c['long_window'], device)
                target = np.zeros(x.shape, np.int64)
                for j, ts in enumerate(targets):
                    target[j, :len(ts)] = ts
                rows, cols = np.nonzero(target)
                neg = known_negatives(batch[rows], matrix, known_ids, rng)
                h = model(x, lengths)[torch.as_tensor(rows, device=device), torch.as_tensor(cols, device=device)]
                pv = model.item(torch.as_tensor(target[rows, cols], device=device))
                nv = model.item(torch.as_tensor(neg, device=device))
                loss = F.softplus(-(h * pv).sum(-1)).mean() + F.softplus((h * nv).sum(-1)).mean()
                loss = loss + c['regularization'] * (pv.square().mean() + nv.square().mean())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                loss_sum += float(loss.detach()) * len(rows)
                n_tok += len(rows)
            print(f'[train] SASRec epoch {epoch + 1}/{c["sasrec_epochs"]}: loss={loss_sum / max(n_tok, 1):.5f}')
        torch.save(model.cpu().state_dict(), out_dir / 'sasrec.pt')


def stage_encode(c: dict, out_dir: Path) -> None:
    if (out_dir / 'text_vectors.npy').exists() and (out_dir / 'text_valid.npy').exists():
        print('[encode] Semantic vectors already exist, skipping.')
        return
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(c['encoder_name'])
    model = AutoModel.from_pretrained(c['encoder_name']).to(c['device']).eval()
    n = len(read_json(out_dir / 'mapping.json')['items'])
    dim = model.config.hidden_size
    vectors = np.zeros((n, dim), dtype=np.float32)
    valid = np.zeros(n, dtype=bool)

    rows = [json.loads(line) for line in (out_dir / 'text_inputs.jsonl').open(encoding='utf-8')]
    bs = c.get('encoder_batch_size', 256)
    for lo in range(0, len(rows), bs):
        batch = rows[lo:lo + bs]
        texts = [
            f"Title: {r.get('title', '')}; Genres: {', '.join(r.get('genres', []))}; Description: {r.get('description', '')}"
            for r in batch
        ]
        enc = tokenizer(texts, padding=True, truncation=True, max_length=c['encoder_max_tokens'], return_tensors='pt').to(c['device'])
        with torch.inference_mode():
            hid = model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1)
            emb = F.normalize((hid * mask).sum(1) / mask.sum(1).clamp_min(1), dim=1).cpu().numpy()
        ids = [r['item'] for r in batch]
        vectors[ids] = emb
        valid[ids] = True

    np.save(out_dir / 'text_vectors.npy', vectors)
    np.save(out_dir / 'text_valid.npy', valid)
    print(f'[encode] Encoded {int(valid.sum())}/{n - 1} semantic item vectors.')


def stage_evaluate(c: dict, out_dir: Path) -> dict:
    pool = Pool(out_dir, c, load_semantic=True)
    tasks = read_json(out_dir / 'development_tasks.json')
    states = [{'user': s['user'], 'history': s['history'], 'timestamp': s['timestamp']} for s in tasks]
    targets = np.asarray([s['target'] for s in tasks], dtype=np.int32)
    n, depth, budget = len(tasks), c['cache_depth'], c['candidate_budget']

    lists_all, summary_rows = [], []
    for name in NAMES:
        arr = np.zeros((n, depth), dtype=np.int32)
        statuses = []
        for lo in range(0, n, c['evaluation_batch_size']):
            batch = states[lo:lo + c['evaluation_batch_size']]
            lists, st = pool.retrieve(name, batch, depth)
            for j, ids in enumerate(lists):
                arr[lo + j, :len(ids)] = ids
            statuses.extend(st)

        # Strict protocol invariants: catalog restriction, seen-history exclusion, deduplication, prefix consistency
        for j, s in enumerate(states):
            ids = arr[j][arr[j] > 0]
            assert len(ids) == len(set(ids.tolist())), f'Duplicate items in {name}'
            assert pool.candidate_mask(name, s)[ids].all(), f'Out-of-catalog item leaked in {name}'
            assert not set(ids.tolist()).intersection(s['history']), f'Seen history item leaked in {name}'

        sample_ids = np.linspace(0, n - 1, min(16, n), dtype=int)
        sample = [states[j] for j in sample_ids]
        short, _ = pool.retrieve(name, sample, min(budget, depth))
        repeated, _ = pool.retrieve(name, sample, depth)
        assert all(np.array_equal(x, y[:min(budget, depth)]) for x, y in zip(short, repeated)), f'Prefix mismatch in {name}'

        lists_all.append(arr)
        rank = np.where(arr == targets[:, None], np.arange(1, depth + 1)[None, :], depth + 1).min(1)
        row = {
            'tool': name,
            'nonempty_rate': float((arr[:, 0] > 0).mean()),
            f'Recall@{budget}': float((rank <= budget).mean()),
            'Recall@10': float((rank <= 10).mean()),
            'NDCG@10': float(np.where(rank <= 10, 1.0 / np.log2(rank + 1.0), 0.0).mean()),
            'status_counts': dict(Counter(statuses)),
        }
        summary_rows.append(row)
        print(f"  [{name:15s}] nonempty={row['nonempty_rate']:.1%} | Recall@{budget}={row[f'Recall@{budget}']:.4f} | NDCG@10={row['NDCG@10']:.4f}")

    hits = np.stack([(a[:, :budget] == targets[:, None]).any(1) for a in lists_all], axis=1)
    union_r = float(hits.any(1).mean())
    report = {'tools': NAMES, 'results': summary_rows, f'union_recall@{budget}': union_r}
    save_json(out_dir / 'validation_report.json', report)
    print(f'[evaluate] All 9 tools passed strict protocol checks! 9-tool union Recall@{budget} = {union_r:.4f}')
    return report


# ==============================================================================
# Self-Contained Smoke Test (Runs in ~2s Without External Datasets)
# ==============================================================================

def run_smoke_test() -> None:
    print('=== Running Self-Contained 9-Tool Protocol Validation Smoke Test ===')
    rng = np.random.default_rng(20261118)
    torch.manual_seed(20261118)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        n_users, n_items, n_cats = 64, 320, 8
        c = {
            'seed': 20261118,
            'dimension': 32,
            'long_window': 20,
            'recent_window': 5,
            'itemcf_neighbors': 25,
            'mf_epochs': 2,
            'mf_batch_size': 128,
            'sasrec_epochs': 2,
            'sasrec_batch_size': 32,
            'learning_rate': 2e-3,
            'regularization': 1e-4,
            'candidate_budget': 50,
            'cache_depth': 100,
            'evaluation_batch_size': 8,
            'device': device,
        }

        fit_u, fit_i = [], []
        offsets = [0]
        for u in range(n_users):
            seq = rng.choice(np.arange(1, n_items - 20), size=18, replace=False)
            fit_u.extend([u] * len(seq))
            fit_i.extend(seq.tolist())
            offsets.append(len(fit_i))

        fit_u_arr = np.asarray(fit_u, dtype=np.int32)
        fit_i_arr = np.asarray(fit_i, dtype=np.int32)
        known = np.zeros(n_items, dtype=bool)
        known[fit_i_arr] = True
        known[0] = False
        pop = np.bincount(fit_i_arr, minlength=n_items).astype(np.float32)
        recent = np.bincount(fit_i_arr[-len(fit_i_arr) // 2:], minlength=n_items).astype(np.float32)

        np.savez_compressed(
            out_dir / 'data.npz',
            fit_users=fit_u_arr,
            fit_items=fit_i_arr,
            fit_offsets=np.asarray(offsets, dtype=np.int64),
            known=known,
            popularity=pop,
            recent_popularity=recent,
        )
        save_json(out_dir / 'mapping.json', {
            'users': [f'U{u}' for u in range(n_users)],
            'items': ['<PAD>'] + [f'I{i}' for i in range(1, n_items)],
        })

        cat_rows = np.arange(1, n_items, dtype=np.int32)
        cat_cols = rng.integers(0, n_cats, size=len(cat_rows), dtype=np.int32)
        cat_mat = sparse.csr_matrix((np.ones(len(cat_rows), np.float32), (cat_rows, cat_cols)), shape=(n_items, n_cats))
        sparse.save_npz(out_dir / 'category.npz', cat_mat)

        vecs = rng.standard_normal((n_items, 32)).astype(np.float32)
        vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8)
        vecs[0] = 0.0
        valid = np.ones(n_items, dtype=bool)
        valid[0] = False
        np.save(out_dir / 'text_vectors.npy', vecs)
        np.save(out_dir / 'text_valid.npy', valid)

        tasks = []
        for u in range(24):
            hist = fit_i_arr[offsets[u]:offsets[u + 1]].tolist()
            unseen = [it for it in np.flatnonzero(known) if it not in hist]
            target = int(rng.choice(unseen))
            tasks.append({'user': u, 'history': hist, 'target': target, 'timestamp': 1_700_000_000_000})
        save_json(out_dir / 'development_tasks.json', tasks)

        stage_train(c, out_dir)
        stage_evaluate(c, out_dir)
    print('=== Smoke Test PASSED: All 9 recall tools verified! ===')


def main() -> None:
    parser = argparse.ArgumentParser(description='Validate & fit the 9 heterogeneous recall tools for QuoTA.')
    parser.add_argument('--smoke_test', action='store_true', help='Run fast synthetic 9-tool validation without external datasets.')
    parser.add_argument('--stage', choices=['prepare', 'train', 'encode', 'evaluate', 'all'], default='all')
    parser.add_argument('--config', default='configs/nine_tool_check.json')
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    c = read_json(ROOT / args.config)
    if c.get('device') == 'cuda' and not torch.cuda.is_available():
        c['device'] = 'cpu'
    out_dir = ROOT / c['output_dir']
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(c['seed'])
    np.random.seed(c['seed'])

    stages = ['prepare', 'train', 'encode', 'evaluate'] if args.stage == 'all' else [args.stage]
    fn_map = {'prepare': stage_prepare, 'train': stage_train, 'encode': stage_encode, 'evaluate': stage_evaluate}
    for st in stages:
        t0 = time.perf_counter()
        print(f'\n--- Running stage: {st} ---')
        fn_map[st](c, out_dir)
        print(f'--- Finished {st} in {time.perf_counter() - t0:.1f}s ---')


if __name__ == '__main__':
    main()
