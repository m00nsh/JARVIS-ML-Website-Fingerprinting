"""Open-world on the real TrafficSliver split data.

Frozen 6-model blend (tsr_* members, no retraining): a split instance is
accepted as monitored when the blended MSP clears a threshold. Protocol
mirrors the main project's refined open-world setup:
- positives: mon TEST instances (19,000), split by page load into
  t-calib / t-eval halves (rng 42)
- negatives: unmon split instances (95,000), split by load into
  n-calib / n-eval halves (rng 42); thresholds come from n-calib only
- pre-registered scores: msp (baseline) and zneg (per-predicted-class
  normalisation, the main project's winner); selection on the calib
  pair by (AUROC + TPR@1%FPR)/2, winner + baseline reported once on
  the eval pair.

Usage:  python -m src.ts_ow
"""
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .cells_data import instance_splits, load_mon, load_unmon
from .config import CKPT_DIR, WORK_DIR
from .models import build_model
from .openworld_eval import L
from .trafficsliver import infer
from .ts_real import DUMMY, POOL, tensors_for

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
TARGET_FPRS = [0.001, 0.01, 0.02, 0.05]


def crit(sp, sn):
    au = roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(sn))],
                       np.r_[sp, sn])
    tpr = (sp >= np.quantile(sn, 0.99)).mean()
    return au, tpr, (au + tpr) / 2


def main():
    # monitored test instances: the FINAL 8-model (v2) blend saved by
    # ts_real --mode select (review G-1: the first run used the 6-model
    # tsr_final.npz)
    f = np.load(WORK_DIR / 'tsr_final_v2.npz', allow_pickle=True)
    pt = f['test_probs']                    # (8, 19000, 95), C4 order
    yt = f['yt']
    arrs_m, site, trace, _ = load_mon()
    _, _, ite = instance_splits(site, trace)
    assert (site[ite] == yt).all()
    mon_blend = pt.mean(0)
    pred = mon_blend.argmax(1)
    s_pos = mon_blend.max(1)

    # unmonitored instances, scored by the same 6 members
    arrs_u, uid, _ = load_unmon()
    arrs_u = [a if len(a) else DUMMY for a in arrs_u]
    uids = np.arange(len(arrs_u))
    probs_u = []
    cache = {}
    for key in f['members']:
        tag, arch, kind = POOL[str(key)]
        ck = (arch, kind)
        if ck not in cache:
            if arch == 'varcnn':
                s = np.load(WORK_DIR / f'tsr_stats_{kind}.npz')
                cache[ck] = tensors_for(arrs_u, uids, arch, kind, s['mu'],
                                        s['sd'], float(s['s_time']))
            else:
                cache[ck] = tensors_for(arrs_u, uids, arch, kind)
        model = build_model(arch, kind, L).to(DEV)
        model.load_state_dict(torch.load(CKPT_DIR / f'{tag}.pt',
                                         map_location=DEV))
        probs_u.append(infer(model, cache[ck]))
        print(f'{tag}: unmon scored', flush=True)
        del model
    unmon_blend = np.mean(probs_u, axis=0)
    pred_u = unmon_blend.argmax(1)
    s_neg = unmon_blend.max(1)

    # load-level calib/eval halves
    te_traces = np.unique(trace[ite])
    tp = np.random.default_rng(42).permutation(len(te_traces))
    t_calib_tr = set(te_traces[tp[:len(tp) // 2]])
    pos_calib = np.array([t in t_calib_tr for t in trace[ite]])
    u_loads = np.unique(uid)
    up = np.random.default_rng(42).permutation(len(u_loads))
    n_calib_ld = set(u_loads[up[:len(up) // 2]])
    neg_calib = np.array([u in n_calib_ld for u in uid])
    tc, te_ = np.where(pos_calib)[0], np.where(~pos_calib)[0]
    nc, ne = np.where(neg_calib)[0], np.where(~neg_calib)[0]
    print(f'pos calib/eval {len(tc)}/{len(te_)}  '
          f'neg calib/eval {len(nc)}/{len(ne)}')

    cand = {'msp': (s_pos, s_neg)}
    mu = np.zeros(95); sd = np.ones(95)
    g_mu, g_sd = s_neg[nc].mean(), s_neg[nc].std() + 1e-8
    for c in range(95):
        s = s_neg[nc][pred_u[nc] == c]
        mu[c], sd[c] = (s.mean(), s.std() + 1e-8) if len(s) >= 10 \
            else (g_mu, g_sd)
    cand['zneg'] = ((s_pos - mu[pred]) / sd[pred],
                    (s_neg - mu[pred_u]) / sd[pred_u])

    print('\n--- selection on calib pair ---')
    best_k, best_c = None, -1
    for k, (sp, sn) in cand.items():
        au, tpr, c = crit(sp[tc], sn[nc])
        print(f'{k:>6s}  AUROC {au * 100:6.2f}  TPR@1% {tpr * 100:6.2f}  '
              f'crit {c * 100:6.2f}')
        if c > best_c:
            best_k, best_c = k, c
    print(f'winner: {best_k}')

    print('\n--- final report on eval pair, once ---')
    out = {}
    for k in dict.fromkeys(['msp', best_k]):
        sp, sn = cand[k]
        y_bin = np.r_[np.ones(len(te_)), np.zeros(len(ne))]
        s_bin = np.r_[sp[te_], sn[ne]]
        au = roc_auc_score(y_bin, s_bin)
        ap = average_precision_score(y_bin, s_bin)
        print(f'\n[{k}]  AUROC = {au * 100:.2f}%   AUPR = {ap * 100:.2f}%')
        print(f'{"target FPR":>10s} {"FPR(eval)":>10s} {"TPR":>8s} '
              f'{"precision":>10s} {"E2E succ(mon)":>8s}')
        rows = []
        for tf in TARGET_FPRS:
            tau = np.quantile(sn[nc], 1 - tf)
            fpr = (sn[ne] >= tau).mean()
            tpr = (sp[te_] >= tau).mean()
            tp_, fp_ = (sp[te_] >= tau).sum(), (sn[ne] >= tau).sum()
            prec = tp_ / max(tp_ + fp_, 1)
            ow = ((pred[te_] == yt[te_]) & (sp[te_] >= tau)).mean()
            rows.append((tf, fpr, tpr, prec, ow))
            print(f'{tf:10.3%} {fpr:10.3%} {tpr:8.2%} {prec:10.2%} '
                  f'{ow:8.2%}')
        out[k] = dict(auroc=au, aupr=ap, rows=np.array(rows))

    np.savez(WORK_DIR / 'tsr_ow.npz', winner=best_k,
             s_pos=s_pos, s_neg=s_neg, z_pos=cand['zneg'][0],
             z_neg=cand['zneg'][1], tc=tc, te=te_, nc=nc, ne=ne,
             **{f'{k}_{m}': v for k, dd in out.items()
                for m, v in dd.items()})
    print(f'\nsaved {WORK_DIR / "tsr_ow.npz"}')


if __name__ == '__main__':
    main()
