"""Open-world on split data, round 2: background-class (96-way) ensemble.

Pre-registered (EXPERIMENTS.md): 4 timing-family members retrained with
the unmon calib half as class 95 (ts_real --ow), uniform blend.
Rules: A = 96-way argmax (reject iff argmax == 95); B = score 1 - p_bg
with tau from the 2,500 unmon-val instances. Reported once on the same
eval pair as ts_ow (pos t-eval 9,500 / neg n-eval 47,500). The hybrid
pairs rule-A detection with the B4 95-way blend for classification.

Usage:  python -m src.ts_ow_bg
"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .cells_data import instance_splits, load_mon, load_unmon
from .config import CKPT_DIR, WORK_DIR
from .models import build_model
from .openworld_eval import L
from .trafficsliver import infer
from .ts_real import DUMMY, tensors_for

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
MEMBERS = [
    ('tsr_varcnn_time_s1_ow', 'varcnn', 'time'),
    ('tsr_df_tik_s42_ow', 'df', 'tik'),
    ('tsr_df_tik_s0_ow', 'df', 'tik'),
    ('tsr_df_both_s42_ow', 'df', 'both'),
]
TARGET_FPRS = [0.01, 0.02, 0.05]


def main():
    arrs_m, site, trace, _ = load_mon()
    arrs_m = [a if len(a) else DUMMY for a in arrs_m]
    _, _, ite = instance_splits(site, trace)
    yt = site[ite]
    arrs_u, uid, _ = load_unmon()
    arrs_u = [a if len(a) else DUMMY for a in arrs_u]

    # same load-level halves as ts_ow / --ow training
    te_traces = np.unique(trace[ite])
    tp = np.random.default_rng(42).permutation(len(te_traces))
    t_calib_tr = set(te_traces[tp[:len(tp) // 2]])
    pos_eval = np.where(~np.array([t in t_calib_tr
                                   for t in trace[ite]]))[0]
    u_loads = np.unique(uid)
    up = np.random.default_rng(42).permutation(len(u_loads))
    calib_loads = u_loads[up[:len(up) // 2]]
    val_loads = set(calib_loads[-500:])
    eval_loads = set(u_loads[up[len(up) // 2:]])
    u_val = [i for i, u in enumerate(uid) if u in val_loads]
    u_eval = [i for i, u in enumerate(uid) if u in eval_loads]
    print(f'pos eval {len(pos_eval)}  neg val/eval '
          f'{len(u_val)}/{len(u_eval)}')

    P = {'te': [], 'nv': [], 'ne': []}
    sets = {'te': (arrs_m, ite), 'nv': (arrs_u, np.array(u_val)),
            'ne': (arrs_u, np.array(u_eval))}
    cache = {}
    for tag, arch, kind in MEMBERS:
        if (arch, kind) not in cache:
            if arch == 'varcnn':
                s = np.load(WORK_DIR / f'tsr_ow_stats_{kind}.npz')
                args = (s['mu'], s['sd'], float(s['s_time']))
            else:
                args = (None, None, None)
            cache[(arch, kind)] = {
                k: tensors_for(a, ids, arch, kind, *args)
                for k, (a, ids) in sets.items()}
        model = build_model(arch, kind, L, n_classes=96).to(DEV)
        model.load_state_dict(torch.load(CKPT_DIR / f'{tag}.pt',
                                         map_location=DEV))
        for k in P:
            P[k].append(infer(model, cache[(arch, kind)][k]))
        print(f'{tag}: scored', flush=True)
        del model
    bl = {k: np.mean(v, axis=0) for k, v in P.items()}

    pred = bl['te'].argmax(1)
    pred_u = bl['ne'].argmax(1)

    # rule A: argmax
    acc_mask = pred[pos_eval] != 95
    tpr_a = acc_mask.mean()
    fpr_a = (pred_u != 95).mean()
    tp_, fp_ = acc_mask.sum(), (pred_u != 95).sum()
    ow_a = ((pred[pos_eval] == yt[pos_eval]) & acc_mask).mean()
    print(f'\n[rule A: 96-way argmax]  TPR = {tpr_a:.2%}  '
          f'FPR = {fpr_a:.2%}  precision = {tp_ / max(tp_ + fp_, 1):.2%}  '
          f'E2E succ(mon) = {ow_a:.2%}')

    # hybrid: rule-A detection + the FINAL 8-model (v2) blend as the
    # classifier. (The first run of this script used the then-final
    # 6-model blend in tsr_final.npz - review item G-1.)
    f = np.load(WORK_DIR / 'tsr_final_v2.npz', allow_pickle=True)
    pred95 = f['test_probs'].mean(0).argmax(1)
    ow_h = ((pred95[pos_eval] == yt[pos_eval]) & acc_mask).mean()
    print(f'[hybrid: bg detect + final 8-model classify]  '
          f'E2E succ(mon) = {ow_h:.2%}')

    # rule B: 1 - p_bg
    s_te = 1 - bl['te'][:, 95]
    s_nv = 1 - bl['nv'][:, 95]
    s_ne = 1 - bl['ne'][:, 95]
    y_bin = np.r_[np.ones(len(pos_eval)), np.zeros(len(s_ne))]
    s_bin = np.r_[s_te[pos_eval], s_ne]
    auroc = roc_auc_score(y_bin, s_bin)
    aupr = average_precision_score(y_bin, s_bin)
    print(f'\n[rule B: 1 - p_bg]  AUROC = {auroc * 100:.2f}%   '
          f'AUPR = {aupr * 100:.2f}%')
    print(f'{"target FPR":>10s} {"FPR(eval)":>10s} {"TPR":>8s} '
          f'{"precision":>10s} {"hybrid E2E(mon)":>14s}')
    rows = []
    for tf in TARGET_FPRS:
        tau = np.quantile(s_nv, 1 - tf)
        fpr = (s_ne >= tau).mean()
        mask = s_te[pos_eval] >= tau
        tpr = mask.mean()
        tp2, fp2 = mask.sum(), (s_ne >= tau).sum()
        prec = tp2 / max(tp2 + fp2, 1)
        ow = ((pred95[pos_eval] == yt[pos_eval]) & mask).mean()
        rows.append((tf, fpr, tpr, prec, ow))
        print(f'{tf:10.3%} {fpr:10.3%} {tpr:8.2%} {prec:10.2%} {ow:14.2%}')

    np.savez(WORK_DIR / 'tsr_ow_bg.npz', auroc=auroc, aupr=aupr,
             pred_bg=pred, pred_u_bg=pred_u,
             rows=np.array(rows), s_te=s_te, s_ne=s_ne, s_nv=s_nv,
             pos_eval=pos_eval,
             rule_a=np.array([tpr_a, fpr_a, ow_a, ow_h]))
    print(f'\nsaved {WORK_DIR / "tsr_ow_bg.npz"}')


if __name__ == '__main__':
    main()
