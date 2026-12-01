"""Open-world score-function comparison on the frozen E6 ensemble.

Pre-registered protocol (EXPERIMENTS.md "OW 개선 라운드"):
- positives (mon test 3,800) split rng(42) -> t-calib 1,900 / t-eval 1,900
- negatives (unmon 10,000)  split rng(42) -> n-calib 5,000 / n-eval 5,000
- every score is computed from the saved member logits (ow_logits.npz);
  the models are untouched.
- selection: mean of AUROC and TPR@FPR1% on the (t-calib, n-calib) pair;
  the winner (and the MSP baseline) is then evaluated ONCE on the
  (t-eval, n-eval) pair.

Usage:  python -m src.ow_score_eval
"""
import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import WORK_DIR

TARGET_FPRS = [0.001, 0.01, 0.02, 0.05]


def base_feats(lg):
    """lg (M, N, 95) member logits -> per-trace feature dict."""
    p = softmax(lg, axis=2)                      # (M, N, 95)
    blend = p.mean(0)
    srt = np.sort(blend, axis=1)
    f = {
        'msp': blend.max(1),
        'margin': srt[:, -1] - srt[:, -2],
        'negent': (blend * np.log(blend + 1e-12)).sum(1),
        'maxlogit': lg.max(2).mean(0),
        'energy': logsumexp(lg, axis=2).mean(0),
        'tv': 0.5 * np.abs(p - blend).sum(2).mean(0),
    }
    for T in (0.5, 2.0, 4.0):
        f[f'mspT{T:g}'] = softmax(lg / T, axis=2).mean(0).max(1)
    return f, blend.argmax(1)


def crit(s_pos, s_neg):
    """Selection criterion: mean of AUROC and TPR at 1% FPR."""
    au = roc_auc_score(np.r_[np.ones(len(s_pos)), np.zeros(len(s_neg))],
                       np.r_[s_pos, s_neg])
    tpr = (s_pos >= np.quantile(s_neg, 0.99)).mean()
    return au, tpr, (au + tpr) / 2


def main():
    d = np.load(WORK_DIR / 'ow_logits.npz')
    lg_t, lg_u, yt = d['logits_test'], d['logits_unmon'], d['yt']

    ft, pred_t = base_feats(lg_t)
    fu, pred_u = base_feats(lg_u)

    rng_p = np.random.default_rng(42).permutation(lg_t.shape[1])
    tc, te = rng_p[:1900], rng_p[1900:]
    rng_n = np.random.default_rng(42).permutation(lg_u.shape[1])
    nc, ne = rng_n[:5000], rng_n[5000:]

    cand = {}
    for k in ('msp', 'margin', 'negent', 'maxlogit', 'energy',
              'mspT0.5', 'mspT2', 'mspT4'):
        cand[k] = (ft[k], fu[k])
    cand['msp-tv'] = (ft['msp'] - ft['tv'], fu['msp'] - fu['tv'])

    # zneg: per-PREDICTED-class z-normalisation of msp against the n-calib
    # negative scores routed to that class (continuous per-class threshold)
    mu = np.zeros(95); sd = np.ones(95)
    g_mu, g_sd = fu['msp'][nc].mean(), fu['msp'][nc].std() + 1e-8
    for c in range(95):
        s = fu['msp'][nc][pred_u[nc] == c]
        mu[c], sd[c] = (s.mean(), s.std() + 1e-8) if len(s) >= 10 \
            else (g_mu, g_sd)
    cand['zneg'] = ((ft['msp'] - mu[pred_t]) / sd[pred_t],
                    (fu['msp'] - mu[pred_u]) / sd[pred_u])

    # learned combiner: LR on the 6 base features, fitted on calib halves
    keys = ['msp', 'margin', 'negent', 'maxlogit', 'energy', 'tv']
    Ft = np.stack([ft[k] for k in keys], 1)
    Fu = np.stack([fu[k] for k in keys], 1)
    m, s = np.r_[Ft[tc], Fu[nc]].mean(0), np.r_[Ft[tc], Fu[nc]].std(0) + 1e-8
    lr = LogisticRegression(max_iter=2000)
    lr.fit(np.r_[(Ft[tc] - m) / s, (Fu[nc] - m) / s],
           np.r_[np.ones(len(tc)), np.zeros(len(nc))])
    cand['lr6'] = (lr.decision_function((Ft - m) / s),
                   lr.decision_function((Fu - m) / s))

    print('--- selection on (t-calib 1,900 / n-calib 5,000) ---')
    print(f'{"score":>8s} {"AUROC":>8s} {"TPR@1%":>8s} {"crit":>8s}')
    best_k, best_c = None, -1
    for k, (sp, sn) in cand.items():
        au, tpr, c = crit(sp[tc], sn[nc])
        print(f'{k:>8s} {au * 100:8.2f} {tpr * 100:8.2f} {c * 100:8.2f}')
        if c > best_c:
            best_k, best_c = k, c

    print(f'\nwinner on calib: {best_k}')
    print('\n--- final report on (t-eval 1,900 / n-eval 5,000), once ---')
    out = {}
    for k in dict.fromkeys(['msp', best_k]):          # baseline + winner
        sp, sn = cand[k]
        y_bin = np.r_[np.ones(len(te)), np.zeros(len(ne))]
        s_bin = np.r_[sp[te], sn[ne]]
        au = roc_auc_score(y_bin, s_bin)
        ap = average_precision_score(y_bin, s_bin)
        print(f'\n[{k}]  AUROC = {au * 100:.2f}%   AUPR = {ap * 100:.2f}%')
        print(f'{"target FPR":>10s} {"FPR(eval)":>10s} {"TPR":>8s} '
              f'{"precision":>10s} {"OW acc":>8s}')
        rows = []
        for tf in TARGET_FPRS:
            tau = np.quantile(sn[nc], 1 - tf)
            fpr = (sn[ne] >= tau).mean()
            tpr = (sp[te] >= tau).mean()
            tp, fp = (sp[te] >= tau).sum(), (sn[ne] >= tau).sum()
            prec = tp / max(tp + fp, 1)
            ow = ((pred_t[te] == yt[te]) & (sp[te] >= tau)).mean()
            rows.append((tf, fpr, tpr, prec, ow))
            print(f'{tf:10.3%} {fpr:10.3%} {tpr:8.2%} {prec:10.2%} '
                  f'{ow:8.2%}')
        out[k] = dict(auroc=au, aupr=ap, rows=np.array(rows))

    np.savez(WORK_DIR / 'ow_scores_cmp.npz',
             winner=best_k, **{f'{k}_{m}': v for k, dd in out.items()
                               for m, v in dd.items()})
    print(f'\nsaved {WORK_DIR / "ow_scores_cmp.npz"}')


if __name__ == '__main__':
    main()
