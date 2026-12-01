"""[Extra credit] Attack on the REAL TrafficSliver split dataset.

One .cell split file = one instance (a single entry OR's view, 5-path
split). Closed world: 95 sites x 200 loads x 5 splits = 95,000
instances; train/val/test split at page-load level (seed 42), so no
view of a test load is seen in training.

Modes
-----
python -m src.ts_real --mode baseline   # undefended-trained E6 vs real splits
python -m src.ts_real --mode train --arch varcnn --input dir --seed 0
python -m src.ts_real --mode train --arch df --input tik --seed 42
python -m src.ts_real --mode ensemble   # blend trained tsr_* models (test, once)
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .cells_data import instance_splits, load_mon
from .config import CKPT_DIR, WORK_DIR
from .data import build_df_input, direction, get_splits, load_monitored
from .models import build_model
from .openworld_eval import L, MEMBERS, build_unmon_varcnn
from .train_cnn import _varcnn_fit_stats
from .trafficsliver import infer, split_observed

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
DUMMY = np.array([1e-9])          # stands in for the few empty instances

ENSEMBLE = [                      # pre-declared blend, uniform weights
    ('tsr_varcnn_dir_s0', 'varcnn', 'dir'),
    ('tsr_varcnn_dir_s1', 'varcnn', 'dir'),
    ('tsr_df_tik_s42', 'df', 'tik'),
]

# Pre-registered member pool and blend candidates (EXPERIMENTS.md,
# Round C version): blends are compared on VAL only; winner tested once.
# Var-CNN members use the sim-augmented recipe (Round A winner),
# DF members the base recipe.
POOL = {
    # legacy keys (first-round B4 blend; ts_ow reads these from
    # tsr_final.npz)
    'dir0': ('tsr_varcnn_dir_s0', 'varcnn', 'dir'),
    'dir1': ('tsr_varcnn_dir_s1', 'varcnn', 'dir'),
    'time1': ('tsr_varcnn_time_s1', 'varcnn', 'time'),
    # Round-C pool
    'dir0s': ('tsr_varcnn_dir_s0_sim', 'varcnn', 'dir'),
    'dir1s': ('tsr_varcnn_dir_s1_sim', 'varcnn', 'dir'),
    'time0s': ('tsr_varcnn_time_s0_sim', 'varcnn', 'time'),
    'time1s': ('tsr_varcnn_time_s1_sim', 'varcnn', 'time'),
    'time2s': ('tsr_varcnn_time_s2_sim', 'varcnn', 'time'),
    'time1e': ('tsr_varcnn_time_s1_sim_e120', 'varcnn', 'time'),
    'tik42': ('tsr_df_tik_s42', 'df', 'tik'),
    'tik0': ('tsr_df_tik_s0', 'df', 'tik'),
    'both42': ('tsr_df_both_s42', 'df', 'both'),
}
C4 = ['dir0s', 'dir1s', 'time0s', 'time1s', 'time2s', 'tik42', 'tik0',
      'both42']
BLENDS = {
    'C1 E0-mirror': ['dir0s', 'dir1s', 'time1s', 'tik42'],
    'C2 upgraded 6': ['dir0s', 'dir1s', 'time1s', 'tik42', 'tik0',
                      'both42'],
    'C3 time-heavy 4': ['time0s', 'time1s', 'time2s', 'tik42'],
    'C4 all 8': C4,
    'C5 all 9 (+e120)': C4 + ['time1e'],
    'C6 val-weighted C4': C4,          # weights ∝ member val accuracy
}


def load_instances():
    arrs, site, trace, split = load_mon()
    arrs = [a if len(a) else DUMMY for a in arrs]
    itr, iva, ite = instance_splits(site, trace)
    print(f'instances: train {len(itr)}, val {len(iva)}, test {len(ite)}')
    return arrs, site, itr, iva, ite, trace


class MixDataset(Dataset):
    """Real split instances, each replaced with probability sim_p by a
    FRESH simulated 5-path BWR split of its load's merged (join) trace -
    unlimited augmentation with zero leakage (train loads only)."""

    def __init__(self, arrs, y, ids, arch, kind, joins, trace, sim_p,
                 mu=None, sd=None, s_time=None):
        self.items = [arrs[i] for i in ids]
        self.y = y[ids]
        self.tr = trace[ids]
        self.joins = joins
        self.arch, self.kind, self.sim_p = arch, kind, sim_p
        self.mu, self.sd, self.s_time = mu, sd, s_time

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        a = self.items[i]
        if self.sim_p > 0:
            rng = np.random.default_rng()
            if rng.random() < self.sim_p:
                j = self.joins[self.tr[i]]
                if len(j) > 1:
                    a = split_observed(j, rng, m=5)
        d = direction(a)
        t = np.abs(a)
        n = len(a)
        k = min(n, L)
        if self.arch == 'df':
            ch = 2 if self.kind == 'both' else 1
            x = np.zeros((ch, L), dtype=np.float32)
            if self.kind == 'tik':
                x[0, :k] = (d * t)[:k]
            elif self.kind == 'both':
                x[0, :k] = d[:k]
                x[1, :k] = (d * t)[:k]
            else:
                x[0, :k] = d[:k]
            return torch.from_numpy(x), self.y[i]
        n_in = int((d < 0).sum())
        dur = t[-1] - t[0] if n > 1 else 0.0
        meta = np.array([n, n_in, n - n_in, n_in / n, (n - n_in) / n, dur,
                         n / (dur + 1e-6)], dtype=np.float32)
        meta = (meta - self.mu) / self.sd
        x = np.zeros((1, L), dtype=np.float32)
        if self.kind == 'dir':
            x[0, :k] = d[:k]
        else:
            x[0, :k] = np.diff(t, prepend=t[0])[:k] / self.s_time
        return torch.from_numpy(x), torch.from_numpy(meta), self.y[i]


def tensors_for(arrs, ids, arch, kind, mu=None, sd=None, s_time=None):
    subs = [arrs[i] for i in ids]
    if arch == 'df':
        return [build_df_input(subs, kind, L)]
    return list(build_unmon_varcnn(subs, kind, mu, sd, s_time))


def mode_baseline():
    """E6 refit members (trained on undefended pkl traces) on real splits."""
    arrs, site, _, _, ite, _ = load_instances()
    yt = site[ite]
    traces, y = load_monitored()
    train_full, _, _, _ = get_splits(y)
    mu, sd, s_time = _varcnn_fit_stats(traces, train_full, L)
    probs = []
    for tag, arch, kind in MEMBERS:
        tensors = tensors_for(arrs, ite, arch, kind, mu, sd, s_time)
        model = build_model(arch, kind, L).to(DEV)
        model.load_state_dict(torch.load(CKPT_DIR / f'{tag}.pt',
                                         map_location=DEV))
        p = infer(model, tensors)
        probs.append(p)
        print(f'{tag:34s} real-split test acc = '
              f'{(p.argmax(1) == yt).mean() * 100:5.2f}%', flush=True)
        del model
    blend = np.mean(probs, axis=0)
    print(f'{"E6 blend (undefended-trained)":34s} real-split test acc = '
          f'{(blend.argmax(1) == yt).mean() * 100:5.2f}%')


def mode_train(arch, kind, seed, epochs, ow=False, sim_p=0.0, init=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    arrs, site, itr, iva, ite, trace = load_instances()
    n_out = 95

    if ow:
        # Background class (96-way) on the split data: the unmon CALIB
        # half (load-level rng-42 split, same halves as ts_ow) joins
        # training as class 95; its last 500 loads are the bg val part.
        # The n-eval half and mon test stay untouched.
        from .cells_data import load_unmon
        arrs_u, uid, _ = load_unmon()
        u_loads = np.unique(uid)
        up = np.random.default_rng(42).permutation(len(u_loads))
        calib_loads = u_loads[up[:len(up) // 2]]
        val_loads = set(calib_loads[-500:])
        tr_loads = set(calib_loads[:-500])
        sel_tr = [i for i, u in enumerate(uid) if u in tr_loads]
        sel_va = [i for i, u in enumerate(uid) if u in val_loads]
        base = len(arrs)
        arrs = arrs + [arrs_u[i] if len(arrs_u[i]) else DUMMY
                       for i in sel_tr + sel_va]
        site = np.concatenate([site,
                               np.full(len(sel_tr) + len(sel_va), 95,
                                       dtype=site.dtype)])
        itr = np.concatenate([itr, base + np.arange(len(sel_tr))])
        iva = np.concatenate([iva, base + len(sel_tr)
                              + np.arange(len(sel_va))])
        n_out = 96
        print(f'ow: +{len(sel_tr)} bg train / {len(sel_va)} bg val '
              f'instances')

    mu = sd = s_time = None
    if arch == 'varcnn':
        mu, sd, s_time = _varcnn_fit_stats([arrs[i] for i in itr],
                                           np.arange(len(itr)), L)
        np.savez(WORK_DIR / f'tsr{"_ow" if ow else ""}_stats_{kind}.npz',
                 mu=mu, sd=sd, s_time=s_time)

    def dl(ids, bs, shuffle):
        tens = tensors_for(arrs, ids, arch, kind, mu, sd, s_time)
        ds = TensorDataset(*[torch.from_numpy(t) for t in tens],
                           torch.from_numpy(site[ids]))
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=2,
                          pin_memory=True, persistent_workers=True)

    if sim_p > 0:
        from .cells_data import load_join
        joins = load_join()
        tr_dl = DataLoader(
            MixDataset(arrs, site, itr, arch, kind, joins, trace, sim_p,
                       mu, sd, s_time),
            batch_size=128, shuffle=True, num_workers=2, pin_memory=True,
            persistent_workers=True)
    else:
        tr_dl = dl(itr, 128, True)
    va_t = tensors_for(arrs, iva, arch, kind, mu, sd, s_time)
    te_t = tensors_for(arrs, ite, arch, kind, mu, sd, s_time)
    yv, yt = site[iva], site[ite]

    model = build_model(arch, kind, L, n_classes=n_out).to(DEV)
    if init:
        # transfer learning: warm-start from an undefended-trained
        # checkpoint of the same architecture (95-way)
        model.load_state_dict(torch.load(CKPT_DIR / f'{init}.pt',
                                         map_location=DEV))
        print(f'initialised from {init}')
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

    tag = (f'tsr_{arch}_{kind}_s{seed}' + ('_sim' if sim_p > 0 else '')
           + ('_ft' if init else '') + ('_ow' if ow else ''))
    if epochs != (60 if arch == 'varcnn' else 30):
        tag += f'_e{epochs}'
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
        if ep % 2 == 0 or bad == 0 or ep == epochs - 1:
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
    arrs, site, _, _, ite, _ = load_instances()
    yt = site[ite]
    probs = []
    for tag, arch, kind in ENSEMBLE:
        path = CKPT_DIR / f'{tag}.pt'
        if not path.exists():
            print(f'{tag}: missing, skipped')
            continue
        if arch == 'varcnn':
            s = np.load(WORK_DIR / f'tsr_stats_{kind}.npz')
            tensors = tensors_for(arrs, ite, arch, kind, s['mu'], s['sd'],
                                  float(s['s_time']))
        else:
            tensors = tensors_for(arrs, ite, arch, kind)
        model = build_model(arch, kind, L).to(DEV)
        model.load_state_dict(torch.load(path, map_location=DEV))
        p = infer(model, tensors)
        probs.append(p)
        print(f'{tag:22s} test = {(p.argmax(1) == yt).mean() * 100:5.2f}%',
              flush=True)
        del model
    blend = np.mean(probs, axis=0)
    acc = (blend.argmax(1) == yt).mean()
    print(f'\nuniform blend of {len(probs)} models: TEST = {acc * 100:.2f}%')
    np.savez(WORK_DIR / 'tsr_ensemble.npz', test_probs=np.array(probs),
             test_acc=acc, yt=yt, ite=ite)


def mode_select():
    """Pre-registered blend selection: members scored on val and test,
    blends B1-B4 compared on VAL, the winner's test accuracy reported
    once (the per-member and per-blend test numbers are stored for the
    record but only the winner's counts as the result)."""
    arrs, site, _, iva, ite, _ = load_instances()
    yv, yt = site[iva], site[ite]
    pv, pt = {}, {}
    for key, (tag, arch, kind) in POOL.items():
        path = CKPT_DIR / f'{tag}.pt'
        if not path.exists():
            print(f'{tag}: missing, skipped')
            continue
        if arch == 'varcnn':
            s = np.load(WORK_DIR / f'tsr_stats_{kind}.npz')
            args = (s['mu'], s['sd'], float(s['s_time']))
        else:
            args = (None, None, None)
        model = build_model(arch, kind, L).to(DEV)
        model.load_state_dict(torch.load(path, map_location=DEV))
        pv[key] = infer(model, tensors_for(arrs, iva, arch, kind, *args))
        pt[key] = infer(model, tensors_for(arrs, ite, arch, kind, *args))
        print(f'{tag:22s} val={(pv[key].argmax(1) == yv).mean() * 100:5.2f}%'
              f'  test={(pt[key].argmax(1) == yt).mean() * 100:5.2f}%',
              flush=True)
        del model

    def blend(ps, keys, name):
        if name.startswith('C6'):      # weights ∝ member val accuracy
            w = np.array([(pv[k].argmax(1) == yv).mean() for k in keys])
            w = w / w.sum()
            return np.tensordot(w, [ps[k] for k in keys], axes=1)
        return np.mean([ps[k] for k in keys], axis=0)

    print('\n--- pre-registered blends, judged on val ---')
    best_name, best_val = None, -1.0
    for name, keys in BLENDS.items():
        if not all(k in pv for k in keys):
            print(f'{name:20s} (member missing, skipped)')
            continue
        va = (blend(pv, keys, name).argmax(1) == yv).mean()
        print(f'{name:20s} val = {va * 100:5.2f}%')
        if va > best_val:
            best_name, best_val = name, va
    keys = BLENDS[best_name]
    acc = (blend(pt, keys, best_name).argmax(1) == yt).mean()
    print(f'\nwinner: {best_name}  ->  TEST = {acc * 100:.2f}%  '
          f'(evaluated once)')
    np.savez(WORK_DIR / 'tsr_final_v2.npz', winner=best_name,
             members=keys, test_acc=acc, yt=yt,
             test_probs=np.array([pt[k] for k in keys]))
    print(f'saved {WORK_DIR / "tsr_final_v2.npz"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True,
                    choices=['baseline', 'train', 'ensemble', 'select'])
    ap.add_argument('--arch', choices=['df', 'varcnn'], default='varcnn')
    ap.add_argument('--input', choices=['dir', 'time', 'tik', 'both'],
                    default='dir')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--ow', action='store_true',
                    help='background class: unmon calib half as class 95')
    ap.add_argument('--sim', type=float, default=0.0,
                    help='prob. of replacing a train instance with a fresh '
                         'simulated 5-path split of its join trace')
    ap.add_argument('--init', default=None,
                    help='checkpoint tag to warm-start from (transfer)')
    a = ap.parse_args()
    if a.epochs is None:
        a.epochs = 60 if a.arch == 'varcnn' else 30
    if a.mode == 'baseline':
        mode_baseline()
    elif a.mode == 'train':
        mode_train(a.arch, a.input, a.seed, a.epochs, ow=a.ow,
                   sim_p=a.sim, init=a.init)
    elif a.mode == 'select':
        mode_select()
    else:
        mode_ensemble()


if __name__ == '__main__':
    main()
