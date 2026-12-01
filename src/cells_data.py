"""Load the real TrafficSliver split dataset (.cell files) and cache it.

Source layout (BigEnough, 5-path TrafficSliver, DeepCoAST release):
    <root>/mon/ts/{site}-{instance}_split_{k}.cell     k = 0..4
    <root>/unmon/ts/{id}_split_{k}.cell
    plus *_join.cell (merged full trace - not used by the attack)

Each .cell line is "time \t direction \t signed_size"; a file is ONE
classification instance (what a single entry OR observed). Files are
converted to the project's signed-timestamp representation
(sign = direction, |value| = seconds; zero times get 1e-9 so the sign
survives) and cached as one pickle per corpus.

Usage:  python -m src.cells_data            # build both caches
"""
import os
import pickle
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .config import CELLS_ROOT, POOL_WORKERS, WORK_DIR

CELL_ROOT = CELLS_ROOT        # config.py의 [빈칸 2] (또는 WF_CELLS_ROOT)
CACHE_DIR = WORK_DIR / 'cache'
MON_RE = re.compile(r'(\d+)-(\d+)_split_(\d+)\.cell$')
UNMON_RE = re.compile(r'(\d+)_split_(\d+)\.cell$')


def _parse_one(path):
    t, d = [], []
    with open(path) as f:
        for line in f:
            p = line.split('\t')
            if len(p) < 2:
                continue
            t.append(float(p[0]))
            d.append(float(p[1]))
    if not t:
        return np.empty(0, dtype=np.float64)
    t = np.asarray(t)
    return np.where(t == 0.0, 1e-9, t) * np.asarray(d)


def _build(sub, regex, out_name):
    files = sorted((CELL_ROOT / sub / 'ts').glob('*_split_*.cell'))
    meta = []
    for p in files:
        m = regex.search(p.name)
        if m:
            meta.append(tuple(int(g) for g in m.groups()) + (str(p),))
    print(f'{sub}: {len(meta)} split files')
    with Pool(POOL_WORKERS) as pool:
        arrs = pool.map(_parse_one, [m[-1] for m in meta], chunksize=256)
    n_empty = sum(len(a) == 0 for a in arrs)
    print(f'{sub}: parsed, {n_empty} empty instances kept as-is')
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_DIR / out_name, 'wb') as f:
        pickle.dump({'arrs': arrs,
                     'ids': np.array([m[:-1] for m in meta], dtype=np.int64)},
                    f, protocol=4)
    print(f'saved {CACHE_DIR / out_name}')


def _build_join():
    """Merged (pre-split) traces, indexed by the SAME dense trace index
    load_mon uses - the augmentation source for simulated splits."""
    files = sorted((CELL_ROOT / 'mon' / 'ts').glob('*_join.cell'))
    meta = []
    for p in files:
        m = re.search(r'(\d+)-(\d+)_join\.cell$', p.name)
        if m:
            meta.append((int(m.group(1)), int(m.group(2)), str(p)))
    print(f'join: {len(meta)} files')
    with Pool(POOL_WORKERS) as pool:
        arrs = pool.map(_parse_one, [m[-1] for m in meta], chunksize=128)
    ids = np.array([m[:2] for m in meta], dtype=np.int64)
    uniq = np.unique(ids, axis=0)
    order = {tuple(u): k for k, u in enumerate(uniq)}
    joins = [None] * len(uniq)
    for (s, i), a in zip(ids, arrs):
        joins[order[(s, i)]] = a
    with open(CACHE_DIR / 'join_cells.pkl', 'wb') as f:
        pickle.dump(joins, f, protocol=4)
    print(f'saved {CACHE_DIR / "join_cells.pkl"}')


def load_join():
    """-> list of 19,000 merged traces, indexed by load_mon's trace index."""
    with open(CACHE_DIR / 'join_cells.pkl', 'rb') as f:
        return pickle.load(f)


def load_mon():
    """-> (arrs, site, trace, split): one entry per instance (95,000)."""
    with open(CACHE_DIR / 'mon_cells.pkl', 'rb') as f:
        d = pickle.load(f)
    site, inst, split = d['ids'].T
    # dense trace index 0..18,999, shared by the 5 splits of one page load
    uniq, trace = np.unique(d['ids'][:, :2], axis=0, return_inverse=True)
    assert len(uniq) == 19_000
    return d['arrs'], site, trace, split


def load_unmon():
    with open(CACHE_DIR / 'unmon_cells.pkl', 'rb') as f:
        d = pickle.load(f)
    uid, split = d['ids'].T
    return d['arrs'], uid, split


def instance_splits(site, trace, seed=42):
    """Trace-level (page-load-level) stratified split, seed 42 - the five
    views of one page load always land on the same side, so no instance
    of a test page load is ever seen in training."""
    n_tr = trace.max() + 1
    tr_site = np.zeros(n_tr, dtype=np.int64)
    tr_site[trace] = site
    idx = np.arange(n_tr)
    train_full, test = train_test_split(idx, test_size=0.2,
                                        stratify=tr_site, random_state=seed)
    train, val = train_test_split(train_full, test_size=0.1,
                                  stratify=tr_site[train_full],
                                  random_state=seed)
    side = np.empty(n_tr, dtype=np.int8)
    side[train], side[val], side[test] = 0, 1, 2
    inst_side = side[trace]
    return (np.where(inst_side == 0)[0], np.where(inst_side == 1)[0],
            np.where(inst_side == 2)[0])


if __name__ == '__main__':
    import sys
    if 'join' in sys.argv:
        _build_join()
    else:
        _build('mon', MON_RE, 'mon_cells.pkl')
        _build('unmon', UNMON_RE, 'unmon_cells.pkl')
