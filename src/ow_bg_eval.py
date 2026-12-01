"""Evaluate the background-class (96-way) ensemble in the open world.

Members: the four E0 recipes retrained with --ow (unmon calib half as
class 95). Protocol matches src.ow_score_eval: final numbers on the
(t-eval 1,900 / n-eval 5,000) pair; thresholds for the score sweep are
calibrated on the 500 unmon-val traces (the only negatives that were
held out of training but are not part of n-eval).

Decision rules:
  A. plain 96-way argmax (no threshold): reject iff argmax == 95
  B. score s = 1 - p(background), threshold swept for target FPRs

Usage:  python -m src.ow_bg_eval
"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import CKPT_DIR, WORK_DIR
from .data import (build_df_input, get_splits, load_monitored,
                   load_unmonitored)
from .models import build_model
from .openworld_eval import L, build_unmon_varcnn
from .train_cnn import _varcnn_fit_stats

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
MEMBERS = [
    ('varcnn_dir_s0_ow', 'varcnn', 'dir'),
    ('varcnn_dir_s1_ow', 'varcnn', 'dir'),
    ('varcnn_time_s1_ow', 'varcnn', 'time'),
    ('df_tik_L5000_noaug_s42_ow', 'df', 'tik'),
]
TARGET_FPRS = [0.01, 0.02, 0.05]       # 500 unmon-val can't resolve 0.1%


@torch.no_grad()
def infer(model, tensors, bs=256):
    out = []
    for s in range(0, len(tensors[0]), bs):
        args = [torch.from_numpy(t[s:s + bs]).to(DEV) for t in tensors]
        out.append(torch.softmax(model(*args).float(), 1).cpu().numpy())
    return np.vstack(out)


def main():
    traces, y = load_monitored()
    _, itr, _, ite = get_splits(y)
    yt = y[ite]
    unmon = load_unmonitored()
    perm = np.random.default_rng(42).permutation(len(unmon))
    calib, ev = perm[:5000], perm[5000:]

    # scaling stats exactly as --ow training saw them: fit rows =
    # monitored train split + the 4,500 unmon training traces
    traces_ext = list(traces) + [unmon[i] for i in calib]
    itr_ext = np.concatenate([itr, len(traces) + np.arange(4500)])
    mu, sd, s_time = _varcnn_fit_stats(traces_ext, itr_ext, L)

    te_traces = [traces[i] for i in ite]
    ne_traces = [unmon[i] for i in ev]
    nv_traces = [unmon[i] for i in calib[4500:]]     # unmon-val 500

    P = {'te': [], 'ne': [], 'nv': []}
    cache = {}
    for tag, arch, kind in MEMBERS:
        if (arch, kind) not in cache:
            if arch == 'df':
                cache[(arch, kind)] = {
                    k: [build_df_input(tr, kind, L)]
                    for k, tr in (('te', te_traces), ('ne', ne_traces),
                                  ('nv', nv_traces))}
            else:
                cache[(arch, kind)] = {
                    k: list(build_unmon_varcnn(tr, kind, mu, sd, s_time))
                    for k, tr in (('te', te_traces), ('ne', ne_traces),
                                  ('nv', nv_traces))}
        model = build_model(arch, kind, L, n_classes=96).to(DEV)
        model.load_state_dict(torch.load(CKPT_DIR / f'{tag}.pt',
                                         map_location=DEV))
        model.eval()
        for k in P:
            P[k].append(infer(model, cache[(arch, kind)][k]))
        print(f'{tag}: scored', flush=True)
        del model
    bl = {k: np.mean(v, axis=0) for k, v in P.items()}

    # positive half split, same as ow_score_eval
    rng_p = np.random.default_rng(42).permutation(len(ite))
    te_half = rng_p[1900:]

    pred = bl['te'].argmax(1)
    pred_u = bl['ne'].argmax(1)
    cw_full = (pred == yt).mean()                 # 96-way closed-world acc
    print(f'\nclosed-world 96-way argmax acc on full mon test: '
          f'{cw_full * 100:.2f}%  (E6 95-way: 98.24%)')

    # --- rule A: argmax ---
    acc_m = (pred[te_half] != 95)
    tpr_a = acc_m.mean()
    fpr_a = (pred_u != 95).mean()
    ow_a = ((pred[te_half] == yt[te_half]) & acc_m).mean()
    tp, fp = acc_m.sum(), (pred_u != 95).sum()
    print(f'\n[rule A: 96-way argmax, no threshold]  (t-eval/n-eval)')
    print(f'  TPR = {tpr_a:.2%}   FPR = {fpr_a:.2%}   '
          f'precision = {tp / (tp + fp):.2%}   E2E succ(mon) = {ow_a:.2%}')

    # hybrid: rule-A detection, classification by the FROZEN E6 ensemble
    # (the adopted final configuration). Acceptance is 100%, so this
    # equals E6's accuracy on the t-eval half by construction.
    e6 = np.load(WORK_DIR / 'refit_ensemble.npz')
    pred_e6 = e6['test_probs'].mean(0).argmax(1)
    ow_h = ((pred_e6[te_half] == yt[te_half]) & acc_m).mean()
    print(f'[hybrid: bg detect + frozen E6 classify]  '
          f'E2E succ(mon) = {ow_h:.2%}')

    # --- rule B: s = 1 - p_bg, tau from unmon-val 500 ---
    s_te = 1 - bl['te'][:, 95]
    s_ne = 1 - bl['ne'][:, 95]
    s_nv = 1 - bl['nv'][:, 95]
    y_bin = np.r_[np.ones(len(te_half)), np.zeros(len(s_ne))]
    s_bin = np.r_[s_te[te_half], s_ne]
    auroc = roc_auc_score(y_bin, s_bin)
    aupr = average_precision_score(y_bin, s_bin)
    print(f'\n[rule B: 1 - p_bg]  AUROC = {auroc * 100:.2f}%   '
          f'AUPR = {aupr * 100:.2f}%')
    print(f'{"target FPR":>10s} {"FPR(eval)":>10s} {"TPR":>8s} '
          f'{"precision":>10s} {"E2E succ(mon)":>8s}')
    rows = []
    for tf in TARGET_FPRS:
        tau = np.quantile(s_nv, 1 - tf)
        fpr = (s_ne >= tau).mean()
        acc_mask = s_te[te_half] >= tau
        tpr = acc_mask.mean()
        tp, fp = acc_mask.sum(), (s_ne >= tau).sum()
        prec = tp / max(tp + fp, 1)
        # accepted traces classified among the 95 monitored classes
        pred95 = bl['te'][:, :95].argmax(1)
        ow = ((pred95[te_half] == yt[te_half]) & acc_mask).mean()
        rows.append((tf, fpr, tpr, prec, ow))
        print(f'{tf:10.3%} {fpr:10.3%} {tpr:8.2%} {prec:10.2%} {ow:8.2%}')

    np.savez(WORK_DIR / 'ow_bg.npz', s_te=s_te, s_ne=s_ne, s_nv=s_nv,
             te_half=te_half, pred=pred, pred_u=pred_u, yt=yt,
             auroc=auroc, aupr=aupr, rows=np.array(rows),
             cw_full=cw_full, rule_a=np.array([tpr_a, fpr_a, ow_a, ow_h]))
    print(f'\nsaved {WORK_DIR / "ow_bg.npz"}')


if __name__ == '__main__':
    main()
