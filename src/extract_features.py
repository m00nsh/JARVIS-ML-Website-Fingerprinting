"""Extract the 246-dim feature matrices and cache them under cache/.

Usage:  python -m src.extract_features
"""
import time

import numpy as np

from .config import CACHE_DIR, N_JOBS
from .data import load_monitored, load_unmonitored
from .features import extract_all, N_FEATURES


def main():
    t0 = time.time()
    traces, y = load_monitored()
    print(f'loaded {len(traces)} monitored traces ({time.time() - t0:.1f}s)')

    X = extract_all(traces, n_jobs=N_JOBS)
    assert X.shape[1] == N_FEATURES, (X.shape, N_FEATURES)
    np.savez_compressed(CACHE_DIR / 'mon_features.npz', X=X, y=y)
    print(f'monitored features {X.shape} ({time.time() - t0:.1f}s)')

    un = load_unmonitored()
    Xu = extract_all(un, n_jobs=N_JOBS)
    np.savez_compressed(CACHE_DIR / 'unmon_features.npz', X=Xu)
    print(f'unmonitored features {Xu.shape} ({time.time() - t0:.1f}s)')


if __name__ == '__main__':
    main()
