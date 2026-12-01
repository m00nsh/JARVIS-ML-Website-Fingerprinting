"""Evaluate the final ensemble built from the _refit checkpoints.

Members and weights were frozen before any refit happened (E0: four models,
uniform). The refit models trained on train+val, so no validation-based
decision is possible or needed here - this script computes test
probabilities for the four refit checkpoints and evaluates the fixed blend
on the test split once.

Usage:  python -m src.refit_eval
"""
import numpy as np
import torch

from .config import CKPT_DIR
from .data import build_df_input, build_varcnn_input, get_splits, load_monitored
from .models import build_model

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

# E0 members -> their refit twins. Weights are uniform, fixed since E0.
MEMBERS = [
    ('varcnn_dir_s0_e35_refit', 'varcnn', 'dir', 5000),
    ('varcnn_dir_s1_e46_refit', 'varcnn', 'dir', 5000),
    ('varcnn_time_s1_e50_refit', 'varcnn', 'time', 5000),
    ('df_tik_L5000_noaug_s42_refit', 'df', 'tik', 5000),
]


@torch.no_grad()
def test_probs(tag, arch, kind, length, traces, train_full, ite):
    if arch == 'df':
        X = build_df_input(traces, kind, length)
        tensors = [X]
    else:
        # The refit trained with scaling statistics from train+val, so the
        # evaluation must standardise the same way.
        X, M = build_varcnn_input(traces, kind, length, fit_ids=train_full)
        tensors = [X, M]
    model = build_model(arch, kind, length).to(DEV)
    model.load_state_dict(torch.load(CKPT_DIR / f'{tag}.pt', map_location=DEV))
    model.eval()
    out = []
    for s in range(0, len(ite), 256):
        sel = ite[s:s + 256]
        args = [torch.from_numpy(t[sel]).to(DEV) for t in tensors]
        out.append(torch.softmax(model(*args).float(), 1).cpu().numpy())
    return np.vstack(out)


def main():
    traces, y = load_monitored()
    train_full, _, _, ite = get_splits(y)
    yt = y[ite]

    probs = []
    for tag, arch, kind, length in MEMBERS:
        p = test_probs(tag, arch, kind, length, traces, train_full, ite)
        print(f'{tag:32s} test={(p.argmax(1) == yt).mean() * 100:5.2f}%',
              flush=True)
        probs.append(p)

    blend = np.mean(probs, axis=0)
    acc = (blend.argmax(1) == yt).mean()
    print(f'\nREFIT ensemble (4 members, uniform) TEST = {acc * 100:.2f}%')
    np.savez(CKPT_DIR.parent / 'refit_ensemble.npz',
             test_probs=np.array(probs), ite=ite, test_acc=acc)


if __name__ == '__main__':
    main()
