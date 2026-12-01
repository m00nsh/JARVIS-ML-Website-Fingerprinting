"""Save per-member LOGITS of the frozen E6 ensemble on mon-test + unmon.

The open-world score-function comparison (MSP vs margin / entropy /
max-logit / energy / disagreement / learned combiner) needs pre-softmax
outputs per member; openworld.npz only stores the blended MSP scores.

Usage:  python -m src.ow_logits
"""
import numpy as np
import torch

from .config import CKPT_DIR, WORK_DIR
from .data import (build_df_input, build_varcnn_input, get_splits,
                   load_monitored, load_unmonitored)
from .models import build_model
from .openworld_eval import L, MEMBERS, build_unmon_varcnn
from .train_cnn import _varcnn_fit_stats

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


@torch.no_grad()
def infer_logits(model, tensors, ids=None, bs=256):
    n = len(tensors[0]) if ids is None else len(ids)
    out = []
    for s in range(0, n, bs):
        sel = slice(s, s + bs) if ids is None else ids[s:s + bs]
        args = [torch.from_numpy(t[sel]).to(DEV) for t in tensors]
        out.append(model(*args).float().cpu().numpy())
    return np.vstack(out)


def main():
    traces, y = load_monitored()
    train_full, _, _, ite = get_splits(y)
    unmon = load_unmonitored()
    mu, sd, s_time = _varcnn_fit_stats(traces, train_full, L)

    lg_test, lg_unmon = [], []
    cache = {}
    for tag, arch, kind in MEMBERS:
        if arch == 'df':
            key = ('df', kind)
            if key not in cache:
                cache[key] = ([build_df_input(traces, kind, L)],
                              [build_df_input(unmon, kind, L)])
        else:
            key = ('varcnn', kind)
            if key not in cache:
                Xm, Mm = build_varcnn_input(traces, kind, L,
                                            fit_ids=train_full)
                cache[key] = ([Xm, Mm],
                              list(build_unmon_varcnn(unmon, kind, mu, sd,
                                                      s_time)))
        mon_t, unm_t = cache[key]
        model = build_model(arch, kind, L).to(DEV)
        model.load_state_dict(torch.load(CKPT_DIR / f'{tag}.pt',
                                         map_location=DEV))
        model.eval()
        lg_test.append(infer_logits(model, mon_t, ids=ite))
        lg_unmon.append(infer_logits(model, unm_t))
        print(f'{tag}: done', flush=True)
        del model

    lg_test, lg_unmon = np.array(lg_test), np.array(lg_unmon)
    # sanity: blended softmax must reproduce the E6 test accuracy
    blend = torch.softmax(torch.from_numpy(lg_test), 2).mean(0).numpy()
    acc = (blend.argmax(1) == y[ite]).mean()
    print(f'blend test acc from logits = {acc * 100:.2f}% (expect 98.24)')
    np.savez(WORK_DIR / 'ow_logits.npz',
             logits_test=lg_test, logits_unmon=lg_unmon, yt=y[ite])
    print(f'saved {WORK_DIR / "ow_logits.npz"}')


if __name__ == '__main__':
    main()
