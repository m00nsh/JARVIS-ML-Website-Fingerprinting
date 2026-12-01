"""Dataset statistics and feature-importance analysis for the report.

Usage:  python -m src.analyze            # both sections
        python -m src.analyze --mode eda
        python -m src.analyze --mode importance
"""
import argparse

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .config import CACHE_DIR, N_JOBS, SEED
from .data import get_splits, load_monitored, load_unmonitored
from .features import FEATURE_NAMES


def eda():
    traces, y = load_monitored()
    lens = np.array([len(a) for a in traces])
    durs = np.array([np.abs(a).max() for a in traces])
    frac_in = np.array([(a < 0).mean() for a in traces])

    print('=== monitored (mon_standard.pkl) ===')
    print(f'traces {len(traces)}, classes {len(np.unique(y))}, '
          f'per class {np.bincount(y)[0]}')
    print(f'length  : min {lens.min()}  p25 {np.percentile(lens, 25):.0f}  '
          f'median {np.median(lens):.0f}  mean {lens.mean():.0f}  '
          f'p75 {np.percentile(lens, 75):.0f}  p95 {np.percentile(lens, 95):.0f}  '
          f'max {lens.max()}')
    print(f'          >= 5000 packets: {(lens >= 5000).mean() * 100:.1f}%   '
          f'>= 9900 (capture cap): {(lens >= 9900).mean() * 100:.1f}%')
    print(f'duration: median {np.median(durs):.1f}s  mean {durs.mean():.1f}s  '
          f'p95 {np.percentile(durs, 95):.1f}s  max {durs.max():.1f}s')
    print(f'incoming fraction: mean {frac_in.mean():.3f}  '
          f'median {np.median(frac_in):.3f}')

    un = load_unmonitored()
    ul = np.array([len(a) for a in un])
    print('\n=== unmonitored (unmon_standard10.pkl) ===')
    print(f'traces {len(un)}, length median {np.median(ul):.0f}  '
          f'mean {ul.mean():.0f}')


def importance(top_k=25):
    d = np.load(CACHE_DIR / 'mon_features.npz')
    X, y = d['X'], d['y']
    itr, _, _, ite = get_splits(y)
    rf = RandomForestClassifier(n_estimators=500, n_jobs=N_JOBS,
                                random_state=SEED).fit(X[itr], y[itr])
    imp = rf.feature_importances_

    print(f'=== top {top_k} features (RandomForest gini importance) ===')
    for r in np.argsort(imp)[::-1][:top_k]:
        print(f'  {FEATURE_NAMES[r]:18s} {imp[r]:.4f}')

    counts = set(FEATURE_NAMES[:8])
    rates = {'duration', 'pkts_per_s', 'in_per_s', 'out_per_s'}
    first_last = {'first30_out', 'first30_in', 'last30_out', 'last30_in'}
    groups = {
        'CUMUL (cumulative curve)': lambda n: n.startswith('cumul_'),
        'counts / bytes': lambda n: n in counts,
        'timing (duration, rate, quartiles, iat)':
            lambda n: n in rates or '_t_q' in n or '_iat_' in n,
        'per-second counts': lambda n: n.startswith('sec'),
        'first / last 30 packets': lambda n: n in first_last,
        'ordering': lambda n: n.startswith(('pos_', 'prec_')),
        'concentration': lambda n: n.startswith('conc'),
        'bursts': lambda n: 'burst' in n,
        'segment split': lambda n: 'seg' in n,
    }
    print('\n=== group importance ===')
    for label, pred in groups.items():
        ids = [i for i, n in enumerate(FEATURE_NAMES) if pred(n)]
        print(f'  {label:42s} total={imp[ids].sum():.3f}  n={len(ids):3d}  '
              f'per-feature={imp[ids].mean():.5f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['eda', 'importance', 'both'],
                    default='both')
    a = ap.parse_args()
    if a.mode in ('eda', 'both'):
        eda()
    if a.mode in ('importance', 'both'):
        print()
        importance()


if __name__ == '__main__':
    main()
