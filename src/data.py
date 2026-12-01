"""Dataset loading, splits, and the input representations used by the models.

A trace is a list of signed relative timestamps:
    sign  -> packet direction (+1 outgoing, -1 incoming)
    |t|   -> relative time in seconds
Packet size is constant (512 B Tor cell), so direction and timing carry all
the information available.
"""
import pickle

import numpy as np
from sklearn.model_selection import train_test_split

from .config import MON_PKL, UNMON_PKL, SEED, TOTAL_URLS, URL_PER_SITE


def load_monitored(path=MON_PKL):
    """Return (traces, y) with 19,000 traces labelled by site (95 classes)."""
    with open(path, 'rb') as f:
        data = pickle.load(f)
    traces, y = [], []
    for url in range(TOTAL_URLS):
        for sample in data[url]:
            traces.append(np.asarray(sample, dtype=np.float64))
            y.append(url // URL_PER_SITE)
    return traces, np.asarray(y, dtype=np.int64)


def load_unmonitored(path=UNMON_PKL):
    """Return 10,000 unmonitored traces (open-world negatives)."""
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return [np.asarray(s, dtype=np.float64) for s in data]


def get_splits(y, seed=SEED):
    """Stratified 80/20 test split, then 10% of train held out for validation.

    Returns (train_full, train, val, test) index arrays. Every experiment in
    this project uses these exact indices so the models stay comparable.
    """
    idx = np.arange(len(y))
    train_full, test = train_test_split(
        idx, test_size=0.2, stratify=y, random_state=seed)
    train, val = train_test_split(
        train_full, test_size=0.1, stratify=y[train_full], random_state=seed)
    return train_full, train, val, test


def direction(a):
    """Signed direction of each packet; the leading 0.0 counts as outgoing."""
    d = np.sign(a)
    d[d == 0] = 1.0
    return d


def build_df_input(traces, kind, length):
    """Fixed-length input for the DF CNN -> (N, C, length) float32.

    kind: 'dir'  direction sequence (+-1)
          'tik'  direction * timestamp (Tik-Tok, PETS'20)
          'both' both of the above as two channels
    """
    channels = 2 if kind == 'both' else 1
    X = np.zeros((len(traces), channels, length), dtype=np.float32)
    for i, a in enumerate(traces):
        aa = a[:length]
        d = direction(aa)
        n = len(aa)
        if kind == 'dir':
            X[i, 0, :n] = d
        elif kind == 'tik':
            X[i, 0, :n] = d * np.abs(aa)
        elif kind == 'both':
            X[i, 0, :n] = d
            X[i, 1, :n] = d * np.abs(aa)
        else:
            raise ValueError(f'unknown kind {kind}')
    return X


def build_varcnn_input(traces, kind, length, fit_ids):
    """Var-CNN input: sequence channel(s) plus 7 metadata features.

    kind: 'dir'  direction sequence
          'time' inter-arrival time sequence
          'logt' log1p-compressed inter-arrival times (IATs are heavy-
                 tailed, so a log transform keeps rare long gaps from
                 dominating the scale)
          'fuse' both, as two channels (the paper's full model)
    Metadata (and the time sequence) are standardised with statistics taken
    from fit_ids only, so no test information leaks into the scaling.
    """
    n_ch = 2 if kind == 'fuse' else 1
    X = np.zeros((len(traces), n_ch, length), dtype=np.float32)
    M = np.zeros((len(traces), 7), dtype=np.float32)
    for i, a in enumerate(traces):
        d = direction(a)
        t = np.abs(a)
        n = len(a)
        n_in = int((d < 0).sum())
        n_out = n - n_in
        dur = t[-1] - t[0] if n > 1 else 0.0
        M[i] = [n, n_in, n_out, n_in / n, n_out / n, dur, n / (dur + 1e-6)]
        k = min(n, length)
        if kind == 'dir':
            X[i, 0, :k] = d[:k]
        elif kind == 'time':
            X[i, 0, :k] = np.diff(t, prepend=t[0])[:k]
        elif kind == 'logt':
            X[i, 0, :k] = np.log1p(np.diff(t, prepend=t[0])[:k] * 1e3)
        elif kind == 'fuse':
            X[i, 0, :k] = d[:k]
            X[i, 1, :k] = np.diff(t, prepend=t[0])[:k]
        else:
            raise ValueError(f'unknown kind {kind}')

    mu = M[fit_ids].mean(axis=0)
    sd = M[fit_ids].std(axis=0) + 1e-8
    M = (M - mu) / sd
    if kind in ('time', 'logt'):
        X = X / (X[fit_ids].std() + 1e-8)
    elif kind == 'fuse':
        X[:, 1] = X[:, 1] / (X[fit_ids][:, 1].std() + 1e-8)
    return X, M
