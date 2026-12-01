"""[Extra credit] Break the TrafficSliver traffic-splitting defense.

TrafficSliver-Net (CCS'20) splits one page load's cells across m entry
circuits, so an adversary at a single entry OR observes only a fraction
of the trace - published WF accuracies collapse to 5~15%.

Simulation (BWR, the paper's strongest scheme): weights w ~ Dirichlet(1)
per page load, cells assigned in batches of U(50,70) to a circuit drawn
from w. The attacker observes ONE random circuit: that subsequence with
its original timestamps is a single classification instance.

Attack idea ("can we improve these?"): the published numbers come from
classifiers built for full traces. We instead train the CNNs ON split
sub-traces, resampling the split every epoch - the defense's own
randomness becomes an unlimited augmentation source - and blend
direction/timing members as in the main pipeline.

Protocol: same seed-42 train/val/test indices as the whole project;
early stopping on val; the test split is evaluated once per final model
and once for the pre-declared uniform blend. Evaluation sub-traces are
deterministic (per-trace seeds), so every model sees identical inputs.

Modes
-----
python -m src.trafficsliver --mode stats      # split-size sanity check
python -m src.trafficsliver --mode baseline   # undefended-trained E6 vs split
python -m src.trafficsliver --mode train --arch varcnn --input dir --seed 0
python -m src.trafficsliver --mode train --arch df --input tik --seed 42
python -m src.trafficsliver --mode ensemble   # blend trained ts_* models
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .config import CKPT_DIR, WORK_DIR
from .data import build_df_input, direction, get_splits, load_monitored
from .models import build_model
from .openworld_eval import L, MEMBERS, build_unmon_varcnn
from .train_cnn import _varcnn_fit_stats

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
M = 3                       # entry circuits (TrafficSliver-Net default range)
BLO, BHI = 50, 70           # BWR batch size, U(50, 70)
EVAL_SEED = 777_000         # per-trace seed base for deterministic eval splits

ENSEMBLE = [                # pre-declared blend, uniform weights
    ('ts_varcnn_dir_s0', 'varcnn', 'dir'),
    ('ts_varcnn_dir_s1', 'varcnn', 'dir'),
    ('ts_df_tik_s42', 'df', 'tik'),
]


def split_observed(a, rng, m=M):
    """BWR split of one trace; return the sub-trace one entry OR observes."""
    n = len(a)
    w = rng.dirichlet(np.ones(m))
    cid = np.empty(n, dtype=np.int8)
    i = 0
    while i < n:
        b = int(rng.integers(BLO, BHI + 1))
        cid[i:i + b] = rng.choice(m, p=w)
        i += b
    sub = a[cid == rng.integers(m)]
    return sub if len(sub) else a[:1]


def fixed_subtraces(traces, ids):
    """Deterministic observed sub-trace per global trace index."""
    return [split_observed(traces[i], np.random.default_rng(EVAL_SEED + i))
            for i in ids]


class TSDataset(Dataset):
    """Training set: a FRESH split + observed circuit every access, so each
    epoch sees a new realisation of the defense (free augmentation)."""

    def __init__(self, traces, y, ids, arch, kind, mu=None, sd=None,
                 s_time=None):
        self.items = [traces[i] for i in ids]
        self.y = y[ids]
        self.arch, self.kind = arch, kind
        self.mu, self.sd, self.s_time = mu, sd, s_time

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rng = np.random.default_rng()
        sub = split_observed(self.items[i], rng)
        d = direction(sub)
        t = np.abs(sub)
        n = len(sub)
        k = min(n, L)
        x = np.zeros((1, L), dtype=np.float32)
        if self.arch == 'df':
            x[0, :k] = (d * t)[:k] if self.kind == 'tik' else d[:k]
            return torch.from_numpy(x), self.y[i]
        n_in = int((d < 0).sum())
        dur = t[-1] - t[0] if n > 1 else 0.0
        meta = np.array([n, n_in, n - n_in, n_in / n, (n - n_in) / n, dur,
                         n / (dur + 1e-6)], dtype=np.float32)
        meta = (meta - self.mu) / self.sd
        if self.kind == 'dir':
            x[0, :k] = d[:k]
        else:
            x[0, :k] = np.diff(t, prepend=t[0])[:k] / self.s_time
        return torch.from_numpy(x), torch.from_numpy(meta), self.y[i]


def eval_tensors(subs, arch, kind, mu, sd, s_time):
    if arch == 'df':
        return [build_df_input(subs, kind, L)]
    return list(build_unmon_varcnn(subs, kind, mu, sd, s_time))


@torch.no_grad()
def infer(model, tensors, bs=256):
    model.eval()
    out = []
    for s in range(0, len(tensors[0]), bs):
        args = [torch.from_numpy(t[s:s + bs]).to(DEV) for t in tensors]
        out.append(torch.softmax(model(*args).float(), 1).cpu().numpy())
    return np.vstack(out)


def _load_all():
    traces, y = load_monitored()
    train_full, itr, iva, ite = get_splits(y)
    return traces, y, train_full, itr, iva, ite


def mode_stats():
    traces, y, _, itr, _, _ = _load_all()
    lens = [len(traces[i]) for i in itr[:2000]]
    subs = fixed_subtraces(traces, itr[:2000])
    slens = [len(s) for s in subs]
    print(f'original cells  median {np.median(lens):.0f}  '
          f'p10 {np.percentile(lens, 10):.0f}  p90 {np.percentile(lens, 90):.0f}')
    print(f'observed cells  median {np.median(slens):.0f}  '
          f'p10 {np.percentile(slens, 10):.0f}  p90 {np.percentile(slens, 90):.0f}')
    print(f'observed fraction of trace: '
          f'{np.mean(np.array(slens) / np.array(lens)):.2%} (expect ~1/{M})')


def mode_baseline():
    """Undefended-trained E6 refit members, evaluated on split test."""
    traces, y, train_full, _, _, ite = _load_all()
    yt = y[ite]
    subs = fixed_subtraces(traces, ite)
    mu, sd, s_time = _varcnn_fit_stats(traces, train_full, L)
    probs = []
    for tag, arch, kind in MEMBERS:
        tensors = eval_tensors(subs, arch, kind, mu, sd, s_time)
        model = build_model(arch, kind, L).to(DEV)
        model.load_state_dict(torch.load(CKPT_DIR / f'{tag}.pt',
                                         map_location=DEV))
        p = infer(model, tensors)
        probs.append(p)
        print(f'{tag:34s} split-test acc = '
              f'{(p.argmax(1) == yt).mean() * 100:5.2f}%', flush=True)
        del model
    blend = np.mean(probs, axis=0)
    print(f'{"E6 blend (undefended-trained)":34s} split-test acc = '
          f'{(blend.argmax(1) == yt).mean() * 100:5.2f}%')


def mode_train(arch, kind, seed, epochs):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    traces, y, _, itr, iva, ite = _load_all()

    mu = sd = s_time = None
    if arch == 'varcnn':
        # scaling stats from one seeded pass of TRAIN sub-traces, matching
        # the distribution the model sees; reused for val/test inputs.
        stat_subs = fixed_subtraces(traces, itr)
        mu, sd, s_time = _varcnn_fit_stats(
            stat_subs, np.arange(len(stat_subs)), L)
        np.savez(WORK_DIR / f'ts_stats_{kind}.npz', mu=mu, sd=sd,
                 s_time=s_time)

    tr_dl = DataLoader(TSDataset(traces, y, itr, arch, kind, mu, sd, s_time),
                       batch_size=128, shuffle=True, num_workers=2,
                       pin_memory=True, persistent_workers=True)
    va_t = eval_tensors(fixed_subtraces(traces, iva), arch, kind,
                        mu, sd, s_time)
    te_t = eval_tensors(fixed_subtraces(traces, ite), arch, kind,
                        mu, sd, s_time)
    yv, yt = y[iva], y[ite]

    model = build_model(arch, kind, L).to(DEV)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    if arch == 'df':
        opt = torch.optim.Adamax(model.parameters(), lr=0.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        patience = epochs
        scaler = None
    else:
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='max', factor=0.3162, patience=5, min_lr=1e-5)
        patience = 12
        scaler = torch.amp.GradScaler('cuda')

    tag = f'ts_{arch}_{kind}_s{seed}'
    best_va, best_state, bad = 0.0, None, 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for batch in tr_dl:
            yb = batch[-1].to(DEV, non_blocking=True)
            args = [b.to(DEV, non_blocking=True) for b in batch[:-1]]
            opt.zero_grad(set_to_none=True)
            if scaler is None:
                criterion(model(*args), yb).backward()
                opt.step()
            else:
                with torch.amp.autocast('cuda'):
                    loss = criterion(model(*args), yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        va = (infer(model, va_t).argmax(1) == yv).mean()
        if arch == 'varcnn':
            sched.step(va)
        else:
            sched.step()
        if va > best_va:
            best_va, bad = va, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or bad == 0 or ep == epochs - 1:
            print(f'[{tag}] ep{ep:03d} val={va * 100:.2f}% '
                  f'best={best_va * 100:.2f}% ({time.time() - t0:.0f}s)',
                  flush=True)
        if bad >= patience:
            print(f'[{tag}] early stop at epoch {ep}')
            break

    model.load_state_dict(best_state)
    te = (infer(model, te_t).argmax(1) == yt).mean()
    print(f'[{tag}] val={best_va * 100:.2f}%  TEST={te * 100:.2f}%')
    torch.save(best_state, CKPT_DIR / f'{tag}.pt')
    print(f'saved {CKPT_DIR / f"{tag}.pt"}')


def mode_ensemble():
    traces, y, _, _, _, ite = _load_all()
    yt = y[ite]
    subs = fixed_subtraces(traces, ite)
    probs = []
    for tag, arch, kind in ENSEMBLE:
        path = CKPT_DIR / f'{tag}.pt'
        if not path.exists():
            print(f'{tag}: missing, skipped')
            continue
        if arch == 'varcnn':
            s = np.load(WORK_DIR / f'ts_stats_{kind}.npz')
            tensors = eval_tensors(subs, arch, kind, s['mu'], s['sd'],
                                   float(s['s_time']))
        else:
            tensors = eval_tensors(subs, arch, kind, None, None, None)
        model = build_model(arch, kind, L).to(DEV)
        model.load_state_dict(torch.load(path, map_location=DEV))
        p = infer(model, tensors)
        probs.append(p)
        print(f'{tag:22s} test = {(p.argmax(1) == yt).mean() * 100:5.2f}%',
              flush=True)
        del model
    blend = np.mean(probs, axis=0)
    acc = (blend.argmax(1) == yt).mean()
    print(f'\nuniform blend of {len(probs)} models: '
          f'TEST = {acc * 100:.2f}%')
    np.savez(WORK_DIR / 'ts_ensemble.npz', test_probs=np.array(probs),
             test_acc=acc, yt=yt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True,
                    choices=['stats', 'baseline', 'train', 'ensemble'])
    ap.add_argument('--arch', choices=['df', 'varcnn'], default='varcnn')
    ap.add_argument('--input', choices=['dir', 'time', 'tik'], default='dir')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=None)
    a = ap.parse_args()
    if a.epochs is None:
        a.epochs = 80 if a.arch == 'varcnn' else 50
    if a.mode == 'stats':
        mode_stats()
    elif a.mode == 'baseline':
        mode_baseline()
    elif a.mode == 'train':
        mode_train(a.arch, a.input, a.seed, a.epochs)
    else:
        mode_ensemble()


if __name__ == '__main__':
    main()
