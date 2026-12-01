"""Build the final ensemble and report the headline number.

Every candidate model is scored on the validation split, a greedy forward
search picks the blend using the validation split ONLY, and the resulting
frozen ensemble is evaluated on the test split exactly once. Keeping the
selection away from the test set is what makes the reported accuracy an
honest estimate rather than an optimistic one.

Usage:  python -m src.ensemble
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from .config import CKPT_DIR, PROBS_DIR, WORK_DIR
from .data import build_df_input, build_varcnn_input, get_splits, load_monitored
from .models import build_model

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

def parse_tag(tag):
    """Recover (arch, input, length) from a checkpoint tag.

    Tags look like df_tik_L5000_noaug_s42[_e100] or
    varcnn_dir[_L10000]_s0 - the length defaults to 5000.
    """
    parts = tag.split('_')
    arch, kind = parts[0], parts[1]
    length = 5000
    for p in parts[2:]:
        if p.startswith('L') and p[1:].isdigit():
            length = int(p[1:])
    return arch, kind, length


def discover_candidates():
    """Every trained checkpoint is a candidate; order is deterministic.

    _refit and _cv checkpoints are excluded: they trained on (part of) the
    validation split, so their validation accuracy is in-sample and would
    corrupt the greedy selection. They are used only by their own
    dedicated evaluations (refit_eval, e19_eval).
    """
    return [dict(tag=p.stem, **dict(zip(('arch', 'input', 'length'),
                                        parse_tag(p.stem))))
            for p in sorted(CKPT_DIR.glob('*.pt'))
            if not p.stem.endswith('_refit') and '_cv' not in p.stem
            and '_fine' not in p.stem       # 950-way heads need a
            and '_ow' not in p.stem]        # dedicated loader; _ow heads
                                            # are 96-way (open-world)


@torch.no_grad()
def _infer(model, tensors, ids, batch=256):
    model.eval()
    out = []
    for start in range(0, len(ids), batch):
        sel = ids[start:start + batch]
        args = [torch.from_numpy(t[sel]).to(DEV) for t in tensors]
        out.append(torch.softmax(model(*args).float(), 1).cpu().numpy())
    return np.vstack(out)


def collect_probabilities():
    """Run every available checkpoint over the validation and test splits."""
    traces, y = load_monitored()
    _, itr, iva, ite = get_splits(y)
    print(f'train {len(itr)}, val {len(iva)}, test {len(ite)}')

    cache = {}
    names, val_probs, test_probs = [], [], []

    for spec in discover_candidates():
        path = CKPT_DIR / f'{spec["tag"]}.pt'
        key = (spec['arch'], spec['input'], spec['length'])
        if key not in cache:
            if spec['arch'] == 'df':
                cache[key] = [build_df_input(traces, spec['input'],
                                             spec['length'])]
            else:
                X, M = build_varcnn_input(traces, spec['input'],
                                          spec['length'], fit_ids=itr)
                cache[key] = [X, M]
        tensors = cache[key]

        model = build_model(spec['arch'], spec['input'], spec['length']).to(DEV)
        model.load_state_dict(torch.load(path, map_location=DEV))
        pv, pt = _infer(model, tensors, iva), _infer(model, tensors, ite)
        print(f'{spec["tag"]:26s} val={(pv.argmax(1) == y[iva]).mean() * 100:5.2f}%'
              f'  test={(pt.argmax(1) == y[ite]).mean() * 100:5.2f}%', flush=True)
        names.append(spec['tag'])
        val_probs.append(pv)
        test_probs.append(pt)
        del model

    # Probability files (classical stack, embedding models, ...) join the
    # pool as-is: anything in probs/ with val_probs + test_probs is a
    # candidate, so new members only need to drop a file there.
    for path in sorted(PROBS_DIR.glob('*.npz')):
        d = np.load(path)
        if 'val_probs' not in d or 'test_probs' not in d:
            continue
        pv, pt = d['val_probs'], d['test_probs']
        print(f'{path.stem:26s} val={(pv.argmax(1) == y[iva]).mean() * 100:5.2f}%'
              f'  test={(pt.argmax(1) == y[ite]).mean() * 100:5.2f}%')
        names.append(path.stem)
        val_probs.append(pv)
        test_probs.append(pt)

    return names, np.array(val_probs), np.array(test_probs), y[iva], y[ite], iva, ite


def greedy_select(names, V, yv, max_steps=40, verbose=True):
    """Forward selection with replacement, scored on the validation split.

    Selecting with replacement lets a strong model be added several times,
    which is how the search expresses a weight rather than a yes/no choice.
    """
    weights = np.zeros(len(names))
    current = np.zeros_like(V[0])
    best = 0.0
    for step in range(max_steps):
        scores = [(((current * weights.sum() + V[k]) / (weights.sum() + 1))
                   .argmax(1) == yv).mean() for k in range(len(names))]
        k = int(np.argmax(scores))
        if scores[k] <= best and step >= 3:
            break
        best = max(best, scores[k])
        current = (current * weights.sum() + V[k]) / (weights.sum() + 1)
        weights[k] += 1
        if verbose:
            print(f'  step{step:02d}  + {names[k]:26s} '
                  f'val={scores[k] * 100:.2f}%')
    return weights / weights.sum(), best


def error_analysis(names, T, yt, weights):
    """Why the blend beats its members: how little their mistakes overlap."""
    members = [i for i, w in enumerate(weights) if w > 0]
    errs = {names[i]: (T[i].argmax(1) != yt) for i in members}
    print('\n--- error analysis on the test split ---')
    for k, e in errs.items():
        print(f'  {k:26s} {e.sum():4d} wrong')
    keys = list(errs)
    print('  pairwise overlap (both wrong / either wrong):')
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = errs[keys[i]], errs[keys[j]]
            print(f'    {keys[i]:22s} vs {keys[j]:22s} '
                  f'{(a & b).sum():3d}/{(a | b).sum():3d} = '
                  f'{(a & b).sum() / max((a | b).sum(), 1) * 100:4.1f}%')
    all_wrong = np.ones(len(yt), bool)
    for e in errs.values():
        all_wrong &= e
    print(f'  all members wrong: {all_wrong.sum()} traces '
          f'-> oracle ceiling {100 * (1 - all_wrong.mean()):.2f}%')


def main():
    names, V, T, yv, yt, iva, ite = collect_probabilities()
    print('\n--- greedy selection on the validation split ---')
    weights, val_acc = greedy_select(names, V, yv)

    chosen = {n: round(float(w), 3) for n, w in zip(names, weights) if w > 0}
    test_acc = (np.tensordot(weights, T, axes=1).argmax(1) == yt).mean()
    print(f'\nfinal members: {chosen}')
    print(f'VAL  accuracy = {val_acc * 100:.2f}%')
    print(f'TEST accuracy = {test_acc * 100:.2f}%   <- evaluated once, after selection')

    # Alternative combiner: logistic regression (slide 16) over every
    # candidate's probabilities, fitted on the validation split. It shares
    # that split with the greedy search, so it is a comparison, not a
    # separately-validated claim.
    Zv = V.transpose(1, 0, 2).reshape(V.shape[1], -1)
    Zt = T.transpose(1, 0, 2).reshape(T.shape[1], -1)
    meta = LogisticRegression(max_iter=2000, C=1.0)
    meta.fit(Zv, yv)
    print(f'LR meta-learner on all candidates: '
          f'TEST = {(meta.predict(Zt) == yt).mean() * 100:.2f}%')

    error_analysis(names, T, yt, weights)

    out = WORK_DIR / 'final_ensemble.npz'
    np.savez(out, names=names, weights=weights, val_probs=V, test_probs=T,
             iva=iva, ite=ite, val_acc=val_acc, test_acc=test_acc)
    print(f'\nsaved {out}')


if __name__ == '__main__':
    main()
