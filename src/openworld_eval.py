"""Open-world evaluation of the frozen E6 ensemble.

The classifier is the final closed-world ensemble, unchanged. A trace is
accepted as its argmax site when the blended softmax maximum (MSP) clears
a threshold, and rejected as "unmonitored" otherwise.

Protocol:
- positives: the untouched monitored test split (3,800 traces)
- negatives: unmon_standard10.pkl, split 5,000 calibration / 5,000 eval
  (seed 42). Thresholds are chosen as quantiles of the CALIBRATION
  negatives only (to hit target FPRs); achieved TPR/FPR are then read on
  the eval half, so the threshold's generalisation is itself tested.
- curves/AUC are computed on mon-test vs the eval half.

Usage:  python -m src.openworld_eval
"""
import numpy as np
import torch
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from .config import CKPT_DIR, WORK_DIR
from .data import (build_df_input, direction, get_splits, load_monitored,
                   load_unmonitored)
from .models import build_model
from .train_cnn import _varcnn_fit_stats

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
L = 5000
MEMBERS = [
    ('varcnn_dir_s0_e35_refit', 'varcnn', 'dir'),
    ('varcnn_dir_s1_e46_refit', 'varcnn', 'dir'),
    ('varcnn_time_s1_e50_refit', 'varcnn', 'time'),
    ('df_tik_L5000_noaug_s42_refit', 'df', 'tik'),
]
TARGET_FPRS = [0.001, 0.005, 0.01, 0.02, 0.05]


def build_unmon_varcnn(unmon, kind, mu, sd, s_time):
    X = np.zeros((len(unmon), 1, L), dtype=np.float32)
    M = np.zeros((len(unmon), 7), dtype=np.float32)
    for i, a in enumerate(unmon):
        d = direction(a)
        t = np.abs(a)
        n = len(a)
        n_in = int((d < 0).sum())
        dur = t[-1] - t[0] if n > 1 else 0.0
        M[i] = [n, n_in, n - n_in, n_in / n, (n - n_in) / n, dur,
                n / (dur + 1e-6)]
        k = min(n, L)
        if kind == 'dir':
            X[i, 0, :k] = d[:k]
        else:                                   # time
            X[i, 0, :k] = np.diff(t, prepend=t[0])[:k] / s_time
    return X, (M - mu) / sd


@torch.no_grad()
def infer(model, tensors, has_meta, bs=256):
    out = []
    for s in range(0, len(tensors[0]), bs):
        args = [torch.from_numpy(t[s:s + bs]).to(DEV) for t in tensors]
        out.append(torch.softmax(model(*args).float(), 1).cpu().numpy())
    return np.vstack(out)


def main():
    traces, y = load_monitored()
    train_full, _, _, ite = get_splits(y)
    yt = y[ite]
    unmon = load_unmonitored()
    print(f'unmonitored traces: {len(unmon)}')

    # scaling statistics exactly as the refit models saw them
    mu, sd, s_time = _varcnn_fit_stats(traces, train_full, L)

    r = np.load(WORK_DIR / 'refit_ensemble.npz')
    mon_blend = r['test_probs'].mean(0)         # (3800, 95), order = MEMBERS
    assert abs((mon_blend.argmax(1) == yt).mean() - r['test_acc']) < 1e-9

    probs_u = []
    cache = {}
    for tag, arch, kind in MEMBERS:
        if arch == 'df':
            key = ('df', kind)
            if key not in cache:
                cache[key] = [build_df_input(unmon, kind, L)]
        else:
            key = ('varcnn', kind)
            if key not in cache:
                cache[key] = list(build_unmon_varcnn(unmon, kind, mu, sd,
                                                     s_time))
        model = build_model(arch, kind, L).to(DEV)
        model.load_state_dict(torch.load(CKPT_DIR / f'{tag}.pt',
                                         map_location=DEV))
        model.eval()
        probs_u.append(infer(model, cache[key], arch == 'varcnn'))
        print(f'{tag}: unmon scored', flush=True)
        del model
    unmon_blend = np.mean(probs_u, axis=0)

    s_pos = mon_blend.max(1)                    # MSP scores
    s_neg = unmon_blend.max(1)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(s_neg))
    calib, ev = perm[:5000], perm[5000:]

    # threshold-free metrics on mon-test vs eval half
    y_bin = np.r_[np.ones(len(s_pos)), np.zeros(len(ev))]
    s_bin = np.r_[s_pos, s_neg[ev]]
    auroc = roc_auc_score(y_bin, s_bin)
    aupr = average_precision_score(y_bin, s_bin)
    print(f'\nAUROC = {auroc * 100:.2f}%   AUPR(mon=positive) = {aupr * 100:.2f}%')
    fpr_c, tpr_c, _ = roc_curve(y_bin, s_bin)
    prec_c, rec_c, _ = precision_recall_curve(y_bin, s_bin)

    pred = mon_blend.argmax(1)
    print(f'\n{"target FPR":>10s} {"tau":>8s} {"FPR(eval)":>10s} {"TPR":>8s} '
          f'{"precision":>10s} {"OW multi-class acc":>19s}')
    rows = []
    for tf in TARGET_FPRS:
        tau = np.quantile(s_neg[calib], 1 - tf)
        fpr = (s_neg[ev] >= tau).mean()
        tpr = (s_pos >= tau).mean()
        tp = (s_pos >= tau).sum()
        fp = (s_neg[ev] >= tau).sum()
        prec = tp / max(tp + fp, 1)
        ow_acc = ((pred == yt) & (s_pos >= tau)).mean()
        rows.append((tf, tau, fpr, tpr, prec, ow_acc))
        print(f'{tf:10.3%} {tau:8.4f} {fpr:10.3%} {tpr:8.2%} '
              f'{prec:10.2%} {ow_acc:19.2%}')

    np.savez(WORK_DIR / 'openworld.npz',
             s_pos=s_pos, s_neg=s_neg, calib=calib, ev=ev,
             mon_pred=pred, yt=yt, auroc=auroc, aupr=aupr,
             roc_fpr=fpr_c, roc_tpr=tpr_c, pr_prec=prec_c, pr_rec=rec_c,
             op_rows=np.array(rows))
    print(f'\nsaved {WORK_DIR / "openworld.npz"}')


if __name__ == '__main__':
    main()
