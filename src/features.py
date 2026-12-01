"""Hand-crafted feature extraction for the classical-ML branch (246 dims).

The dataset itself has no features: each trace is only a sequence of signed
timestamps. Slide 14 derives four continuous sequence representations from
it (sizes, timestamps, cumulative sizes, bursts); slide 15 turns those into
fixed-width statistics. This module implements that second step, combining
CUMUL (Panchenko, NDSS'16) with k-FP style statistics (Hayes, USENIX'16).
"""
import numpy as np

N_CUMUL = 100     # interpolated points on the cumulative-size curve
N_CHUNKS = 20     # subsampled concentration chunks
SEC_BINS = 20     # per-second packet counts over the first 20 s


def _names():
    names = ['n_pkts', 'n_in', 'n_out', 'frac_in', 'frac_out',
             'bytes_in', 'bytes_out', 'bytes_total']
    names += [f'cumul_{i}' for i in range(N_CUMUL)]
    names += ['duration', 'pkts_per_s', 'in_per_s', 'out_per_s']
    for g in ('all', 'in', 'out'):
        names += [f'{g}_t_q{q}' for q in (25, 50, 75, 100)]
    for g in ('all', 'in', 'out'):
        names += [f'{g}_iat_{s}' for s in ('max', 'mean', 'std', 'q75', 'med')]
    names += [f'sec_all_{i}' for i in range(SEC_BINS)]
    names += [f'sec_out_{i}' for i in range(SEC_BINS)]
    names += ['sec_mean', 'sec_std', 'sec_max', 'sec_med']
    names += ['first30_out', 'first30_in', 'last30_out', 'last30_in']
    names += ['pos_out_mean', 'pos_out_std', 'pos_in_mean', 'pos_in_std',
              'prec_in_mean', 'prec_in_std']
    names += ['conc_mean', 'conc_std', 'conc_max', 'conc_med', 'conc_sum']
    names += [f'conc_{i}' for i in range(N_CHUNKS)]
    for g in ('outburst', 'inburst'):
        names += [f'{g}_{s}' for s in
                  ('cnt', 'mean', 'std', 'max', 'med', 'gt5', 'gt10', 'gt20')]
    for k in (2, 4):
        for i in range(k):
            names += [f'out_sum_{k}seg{i}', f'out_frac_{k}seg{i}']
    return names


FEATURE_NAMES = _names()
N_FEATURES = len(FEATURE_NAMES)


def extract_one(trace):
    """Turn one trace into a fixed-length feature vector."""
    a = np.asarray(trace, dtype=np.float64)
    t = np.abs(a)
    d = np.sign(a)
    d[d == 0] = 1.0                 # leading 0.0 timestamp is an outgoing packet
    n = len(a)
    sizes = d * 512.0               # Tor cells are a constant 512 bytes

    f = []

    # --- basic counts -----------------------------------------------------
    out_mask = d > 0
    in_mask = ~out_mask
    n_out = int(out_mask.sum())
    n_in = n - n_out
    f += [n, n_in, n_out, n_in / n, n_out / n,
          n_in * 512.0, n_out * 512.0, n * 512.0]

    # --- CUMUL: cumulative size curve sampled at 100 points ---------------
    csum = np.cumsum(sizes)
    f += list(np.interp(np.linspace(1, n, N_CUMUL), np.arange(1, n + 1), csum))

    # --- timing -----------------------------------------------------------
    dur = t[-1] - t[0] if n > 1 else 0.0
    f += [dur, n / (dur + 1e-6), n_in / (dur + 1e-6), n_out / (dur + 1e-6)]
    for mask in (slice(None), in_mask, out_mask):
        tt = t[mask]
        f += list(np.percentile(tt, [25, 50, 75, 100])
                  if len(tt) >= 2 else np.zeros(4))
    for mask in (slice(None), in_mask, out_mask):
        tt = t[mask]
        if len(tt) >= 3:
            iat = np.diff(tt)
            f += [iat.max(), iat.mean(), iat.std(),
                  np.percentile(iat, 75), np.median(iat)]
        else:
            f += [0.0] * 5

    # --- per-second packet counts ----------------------------------------
    sec = np.minimum(t.astype(np.int64), SEC_BINS - 1)
    cnt_all = np.bincount(sec, minlength=SEC_BINS)[:SEC_BINS]
    cnt_out = np.bincount(sec[out_mask], minlength=SEC_BINS)[:SEC_BINS]
    f += list(cnt_all) + list(cnt_out)
    f += [cnt_all.mean(), cnt_all.std(), cnt_all.max(), float(np.median(cnt_all))]

    # --- first / last 30 packets -----------------------------------------
    f += [int(out_mask[:30].sum()), int(in_mask[:30].sum()),
          int(out_mask[-30:].sum()), int(in_mask[-30:].sum())]

    # --- packet ordering (k-FP) ------------------------------------------
    pos_out = np.where(out_mask)[0].astype(np.float64)
    pos_in = np.where(in_mask)[0].astype(np.float64)
    for p in (pos_out, pos_in):
        f += [p.mean(), p.std()] if len(p) >= 2 else [0.0, 0.0]
    prec_in = np.cumsum(in_mask)[out_mask].astype(np.float64)
    f += [prec_in.mean(), prec_in.std()] if len(prec_in) >= 2 else [0.0, 0.0]

    # --- concentration: outgoing packets per 20-packet chunk --------------
    nch = n // 20
    if nch >= 1:
        conc = out_mask[:nch * 20].reshape(nch, 20).sum(axis=1).astype(np.float64)
        f += [conc.mean(), conc.std(), conc.max(), float(np.median(conc)),
              conc.sum()]
        f += list(conc[np.linspace(0, nch - 1, N_CHUNKS).astype(int)])
    else:
        f += [0.0] * (5 + N_CHUNKS)

    # --- bursts: runs of consecutive same-direction packets ---------------
    run_ends = np.append(np.where(np.diff(d) != 0)[0], n - 1)
    run_lens = np.diff(np.append(-1, run_ends)).astype(np.float64)
    run_dirs = d[run_ends]
    for b in (run_lens[run_dirs > 0], run_lens[run_dirs < 0]):
        if len(b) >= 1:
            f += [len(b), b.mean(), b.std(), b.max(), float(np.median(b)),
                  float((b > 5).sum()), float((b > 10).sum()),
                  float((b > 20).sum())]
        else:
            f += [0.0] * 8

    # --- outgoing packets per halves and quarters -------------------------
    for k in (2, 4):
        edges = np.linspace(0, n, k + 1).astype(int)
        for i in range(k):
            seg = out_mask[edges[i]:edges[i + 1]]
            f += [float(seg.sum()), float(seg.mean()) if len(seg) else 0.0]

    return np.asarray(f, dtype=np.float32)


def extract_all(traces, n_jobs=40):
    from joblib import Parallel, delayed
    feats = Parallel(n_jobs=n_jobs, batch_size=256)(
        delayed(extract_one)(tr) for tr in traces)
    return np.vstack(feats)
