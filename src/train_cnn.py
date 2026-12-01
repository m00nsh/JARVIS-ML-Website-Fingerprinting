"""Train one CNN candidate and save its checkpoint.

Examples
--------
# DF CNN on the direction sequence (the v1 recipe: no augmentation, 50 epochs)
python -m src.train_cnn --arch df --input dir --len 5000 --seed 42

# DF CNN on the full-length sequence with packet-drop augmentation
python -m src.train_cnn --arch df --input both --len 10000 --augment --seed 0

# Var-CNN direction stream
python -m src.train_cnn --arch varcnn --input dir --seed 0

The checkpoint name encodes the recipe, e.g. ckpt/df_dir_L10000_aug_s0.pt,
and src/ensemble.py looks the models up by those names.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from .config import CKPT_DIR, HIST_DIR
from .data import (build_varcnn_input, direction, get_splits, load_monitored)
from .models import build_model

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

# Random prefix truncation: keep only the first r of a trace with
# probability TRUNC_PROB, r ~ U(TRUNC_MIN_FRAC, 1). It simulates partial /
# early-aborted captures - the regime where the E0 ensemble makes most of
# its validation errors (<1000-packet traces: 4.0% error vs 0.56% overall).
TRUNC_PROB = 0.6
TRUNC_MIN_FRAC = 0.15
TRUNC_MIN_PKTS = 30

# Intra-class splice: with probability MIX_PROB, replace the tail of a
# trace with the tail of ANOTHER training trace of the same class, cut at
# the same relative position and shifted for time continuity. Two captures
# of one page load are interchangeable realisations, so the splice is a
# realistic new sample - combinatorially more data without leaving the
# class manifold. Time scale: multiply timestamps by U(0.7, 1.4) to
# simulate network-speed variation (affects timing channels + metadata).
MIX_PROB = 0.5
TSCALE_PROB = 0.5


def _splice(d, t, db, tb):
    """Head of (d, t) + tail of (db, tb), time-shifted for continuity."""
    u = np.random.uniform(0.3, 0.7)
    ka = max(1, int(len(d) * u))
    kb = min(len(db) - 1, max(0, int(len(db) * u)))
    shift = t[ka - 1] - tb[kb]
    return (np.concatenate([d[:ka], db[kb:]]),
            np.concatenate([t[:ka], tb[kb:] + shift]))


class TraceDataset(Dataset):
    """Pads traces to a fixed length, optionally dropping random packets.

    The augmentation simulates a slightly different capture of the same page
    load, which matters here because each class has only 144 training traces
    (160 for a refit on train+val).
    """

    def __init__(self, traces, y, ids, kind, length, augment=False,
                 drop_max=0.12, drop_prob=0.7, trunc=False, mix=False,
                 tscale=False):
        self.items = [traces[i][:length] for i in ids]
        self.y = y[ids]
        self.kind = kind
        self.length = length
        self.augment = augment
        self.drop_max = drop_max
        self.drop_prob = drop_prob
        self.trunc = trunc
        self.mix = mix
        self.tscale = tscale
        self.by_class = {}
        for j, lbl in enumerate(self.y):
            self.by_class.setdefault(int(lbl), []).append(j)
        self.channels = 2 if kind == 'both' else 1

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        a = self.items[i]
        if self.trunc and np.random.rand() < TRUNC_PROB:
            a = a[:max(TRUNC_MIN_PKTS,
                       int(len(a) * np.random.uniform(TRUNC_MIN_FRAC, 1.0)))]
        d = direction(a)
        t = np.abs(a)
        if self.mix and np.random.rand() < MIX_PROB:
            j = np.random.choice(self.by_class[int(self.y[i])])
            if j != i:
                b = self.items[j]
                d, t = _splice(d, t, direction(b), np.abs(b))
        if self.tscale and np.random.rand() < TSCALE_PROB:
            t = t * np.random.uniform(0.7, 1.4)
        if self.augment and np.random.rand() < self.drop_prob:
            keep = np.random.rand(len(d)) >= np.random.uniform(0, self.drop_max)
            d, t = d[keep], t[keep]
        n = min(len(d), self.length)       # a splice can exceed the window
        d, t = d[:n], t[:n]
        x = np.zeros((self.channels, self.length), dtype=np.float32)
        if self.kind == 'dir':
            x[0, :n] = d
        elif self.kind == 'tik':
            x[0, :n] = d * t
        else:
            x[0, :n] = d
            x[1, :n] = d * t
        return torch.from_numpy(x), self.y[i]


class VarCNNTruncDataset(Dataset):
    """Var-CNN inputs built on the fly with random prefix truncation.

    The metadata (packet counts, duration, rate) are recomputed from the
    truncated trace, so the model sees consistent (sequence, metadata)
    pairs for short captures. Scaling statistics come from the untruncated
    training rows - the same statistics the evaluation inputs use.
    """

    def __init__(self, traces, y, ids, kind, length, mu, sd, s_time,
                 trunc=True, mix=False, tscale=False):
        self.items = [traces[i] for i in ids]
        self.y = y[ids]
        self.kind = kind
        self.length = length
        self.mu, self.sd, self.s_time = mu, sd, s_time
        self.trunc = trunc
        self.mix = mix
        self.tscale = tscale
        self.by_class = {}
        for j, lbl in enumerate(self.y):
            self.by_class.setdefault(int(lbl), []).append(j)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        a = self.items[i]
        if self.trunc and np.random.rand() < TRUNC_PROB:
            a = a[:max(TRUNC_MIN_PKTS,
                       int(len(a) * np.random.uniform(TRUNC_MIN_FRAC, 1.0)))]
        d = direction(a)
        t = np.abs(a)
        if self.mix and np.random.rand() < MIX_PROB:
            j = np.random.choice(self.by_class[int(self.y[i])])
            if j != i:
                b = self.items[j]
                d, t = _splice(d, t, direction(b), np.abs(b))
        if self.tscale and np.random.rand() < TSCALE_PROB:
            t = t * np.random.uniform(0.7, 1.4)
        n = len(d)
        n_in = int((d < 0).sum())
        dur = t[-1] - t[0] if n > 1 else 0.0
        m = np.array([n, n_in, n - n_in, n_in / n, (n - n_in) / n, dur,
                      n / (dur + 1e-6)], dtype=np.float32)
        m = (m - self.mu) / self.sd
        x = np.zeros((1, self.length), dtype=np.float32)
        k = min(n, self.length)
        if self.kind == 'dir':
            x[0, :k] = d[:k]
        else:                                   # time
            x[0, :k] = np.diff(t, prepend=t[0])[:k] / self.s_time
        return torch.from_numpy(x), torch.from_numpy(m), self.y[i]


def _varcnn_fit_stats(traces, fit_ids, length):
    """Raw metadata mean/std and time-channel scale over the fit rows,
    matching build_varcnn_input's standardisation exactly."""
    M = np.zeros((len(fit_ids), 7), dtype=np.float32)
    iat = np.zeros((len(fit_ids), length), dtype=np.float32)
    for j, i in enumerate(fit_ids):
        a = traces[i]
        d = direction(a)
        t = np.abs(a)
        n = len(a)
        n_in = int((d < 0).sum())
        dur = t[-1] - t[0] if n > 1 else 0.0
        M[j] = [n, n_in, n - n_in, n_in / n, (n - n_in) / n, dur,
                n / (dur + 1e-6)]
        k = min(n, length)
        iat[j, :k] = np.diff(t, prepend=t[0])[:k]
    return M.mean(0), M.std(0) + 1e-8, iat.std() + 1e-8


def _evaluate(model, loader, has_meta, fold950=False):
    model.eval()
    correct = total = 0
    probs = []
    with torch.no_grad():
        for batch in loader:
            yb = batch[-1]
            args = [b.to(DEV, non_blocking=True) for b in batch[:-1]]
            with torch.amp.autocast('cuda', enabled=(DEV == 'cuda' and has_meta)):
                out = model(*args)
            p = torch.softmax(out.float(), 1)
            if fold950:
                # fine-grained 950-way output -> site probabilities: the
                # ten URLs of a site are consecutive (site = url // 10)
                p = p.reshape(len(p), 95, 10).sum(2)
            probs.append(p.cpu())
            correct += (p.argmax(1).cpu() == yb).sum().item()
            total += len(yb)
    return correct / total, torch.cat(probs).numpy()


def train(arch, input_kind, length, seed, augment, epochs, refit=False,
          trunc=False, wd=0.0, cos=False, fold=None, kfolds=5,
          mix=False, tscale=False, fine=False, ow=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True

    traces, y = load_monitored()
    train_full, itr, iva, ite = get_splits(y)
    if ow:
        # Open-world background class: the unmonitored CALIBRATION half
        # (same seed-42 permutation as openworld_eval) joins training as
        # class 95, split 4,500 train / 500 val. The EVAL half of the
        # negatives and the monitored test split stay untouched, so the
        # final open-world numbers remain honest.
        from .data import load_unmonitored
        unmon = load_unmonitored()
        calib = np.random.default_rng(42).permutation(len(unmon))[:5000]
        base = len(y)
        traces = list(traces) + [unmon[i] for i in calib]
        y = np.concatenate([y, np.full(len(calib), 95, dtype=np.int64)])
        itr = np.concatenate([itr, base + np.arange(4500)])
        iva = np.concatenate([iva, base + np.arange(4500, 5000)])
    if fold is not None:
        # k-fold cross-fitting over train+val: every sample is trained on
        # by k-1 of the k fold models, and each model early-stops on its
        # own held-out fold. The test split is untouched.
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(kfolds, shuffle=True, random_state=42)
        tr_rel, va_rel = list(skf.split(np.zeros(len(train_full)),
                                        y[train_full]))[fold]
        itr, iva = train_full[tr_rel], train_full[va_rel]
    if refit:
        # Final refit: fold the validation split back into training. The
        # resulting checkpoint must never join the validation-based greedy
        # pool (its val accuracy would be in-sample), so it gets a _refit
        # tag which src.ensemble excludes.
        itr = train_full
    has_meta = (arch == 'varcnn')
    # Fine-grained supervision: train at URL granularity (950 classes, ten
    # consecutive URLs per site), evaluate at site granularity by summing.
    y_tr = (np.arange(len(y)) // 20).astype(np.int64) if fine else y
    n_out = 950 if fine else (96 if ow else 95)

    if arch == 'df':
        def mk(ids, bs, shuffle, aug=False, tr=False, mx=False, ts=False,
               lbl=y):
            return DataLoader(
                TraceDataset(traces, lbl, ids, input_kind, length,
                             augment=aug, trunc=tr, mix=mx, tscale=ts),
                batch_size=bs, shuffle=shuffle, num_workers=2,
                pin_memory=True, persistent_workers=True)
        tr_dl = mk(itr, 128, True, aug=augment, tr=trunc, mx=mix, ts=tscale,
                   lbl=y_tr)
        va_dl, te_dl = mk(iva, 256, False), mk(ite, 256, False)
    else:
        X, M = build_varcnn_input(traces, input_kind, length, fit_ids=itr)

        def mk(ids, bs, shuffle, lbl=y):
            ds = TensorDataset(torch.from_numpy(X[ids]),
                               torch.from_numpy(M[ids]),
                               torch.from_numpy(lbl[ids]))
            return DataLoader(ds, batch_size=bs, shuffle=shuffle,
                              num_workers=2, pin_memory=True,
                              persistent_workers=True)
        if trunc or mix or tscale:
            mu, sd, s_time = _varcnn_fit_stats(traces, itr, length)
            tr_dl = DataLoader(
                VarCNNTruncDataset(traces, y_tr, itr, input_kind, length,
                                   mu, sd, s_time, trunc=trunc, mix=mix,
                                   tscale=tscale),
                batch_size=128, shuffle=True, num_workers=2,
                pin_memory=True, persistent_workers=True)
        else:
            tr_dl = mk(itr, 128, True, lbl=y_tr)
        va_dl, te_dl = mk(iva, 256, False), mk(ite, 256, False)

    model = build_model(arch, input_kind, length, n_classes=n_out).to(DEV)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    if arch == 'df':
        opt = torch.optim.Adamax(model.parameters(), lr=0.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        patience = epochs                       # DF runs the full schedule
        scaler = None
    elif refit or cos:
        # Fixed cosine schedule over --epochs: for a refit there is no
        # validation set to drive the plateau scheduler; with --cos it is
        # a tuning variant (the best epoch is still picked on val).
        opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        patience = epochs
        scaler = torch.amp.GradScaler('cuda')
    else:
        opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=wd)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='max', factor=0.3162, patience=5, min_lr=1e-5)
        patience = 12                           # Var-CNN stops early
        scaler = torch.amp.GradScaler('cuda')

    if arch == 'df':
        tag = f'df_{input_kind}_L{length}_{"aug" if augment else "noaug"}_s{seed}'
        if trunc:
            tag = tag.replace(f'_s{seed}', f'_trunc_s{seed}')
    elif length == 5000:
        tag = (f'varcnn_{input_kind}_trunc_s{seed}' if trunc
               else f'varcnn_{input_kind}_s{seed}')  # the original naming
    else:
        tag = f'varcnn_{input_kind}_L{length}_s{seed}'
        if trunc:
            tag = tag.replace(f'_s{seed}', f'_trunc_s{seed}')
    default_epochs = 150 if arch == 'varcnn' else (80 if augment else 50)
    if epochs != default_epochs:
        tag += f'_e{epochs}'
    if wd > 0:
        tag += f'_wd{wd:g}'
    if cos and not refit:
        tag += '_cos'
    if mix:
        tag += '_mix'
    if tscale:
        tag += '_ts'
    if fine:
        tag += '_fine'
    if ow:
        tag += '_ow'
    if fold is not None:
        tag += f'_cv{fold}'
    if refit:
        tag += '_refit'
    best_va, best_state, bad = 0.0, None, 0
    history = []                                  # val accuracy, one per epoch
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

        if refit:
            sched.step()
            if ep % 10 == 0 or ep == epochs - 1:
                print(f'[{tag}] ep{ep:03d} ({time.time() - t0:.0f}s)',
                      flush=True)
            continue
        va, _ = _evaluate(model, va_dl, has_meta, fold950=fine)
        history.append(va)
        if arch == 'varcnn' and not cos:
            sched.step(va)
        else:
            sched.step()
        if va > best_va:
            best_va, bad = va, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or ep == epochs - 1 or bad == 0:
            print(f'[{tag}] ep{ep:03d} val={va * 100:.2f}% '
                  f'best={best_va * 100:.2f}% ({time.time() - t0:.0f}s)',
                  flush=True)
        if bad >= patience:
            print(f'[{tag}] early stop at epoch {ep}')
            break

    if refit:
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    te, _ = _evaluate(model, te_dl, has_meta, fold950=fine)
    if refit:
        print(f'[{tag}] TEST={te * 100:.2f}%  (refit on train+val, '
              f'final-epoch weights)')
    else:
        print(f'[{tag}] val={best_va * 100:.2f}%  TEST={te * 100:.2f}%')
    torch.save(best_state, CKPT_DIR / f'{tag}.pt')
    if not refit:                      # a refit run has no validation curve
        with open(HIST_DIR / f'{tag}.json', 'w') as f:
            json.dump({'tag': tag, 'arch': arch, 'input': input_kind,
                       'length': length, 'seed': seed, 'augment': augment,
                       'val_history': history, 'best_val': best_va,
                       'test_acc': te}, f)
    print(f'saved {CKPT_DIR / f"{tag}.pt"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', choices=['df', 'varcnn'], required=True)
    ap.add_argument('--input',
                    choices=['dir', 'tik', 'both', 'time', 'logt', 'fuse'],
                    required=True)
    ap.add_argument('--len', type=int, default=5000, dest='length')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--augment', action='store_true')
    ap.add_argument('--trunc', action='store_true',
                    help='random prefix truncation augmentation (short-'
                         'trace specialist)')
    ap.add_argument('--wd', type=float, default=0.0,
                    help='Adam weight decay (tuning variant)')
    ap.add_argument('--cos', action='store_true',
                    help='fixed cosine LR schedule over --epochs instead '
                         'of ReduceLROnPlateau (tuning variant)')
    ap.add_argument('--mix', action='store_true',
                    help='intra-class splice augmentation')
    ap.add_argument('--fine', action='store_true',
                    help='train at URL granularity (950-way), evaluate at '
                         'site granularity by summing url probabilities')
    ap.add_argument('--tscale', action='store_true',
                    help='random time-axis scaling augmentation')
    ap.add_argument('--fold', type=int, default=None,
                    help='k-fold index over train+val (0-based); trains on '
                         'the other folds, early-stops on this one')
    ap.add_argument('--kfolds', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--refit', action='store_true',
                    help='train on train+val with a fixed cosine schedule; '
                         'use --epochs to set the budget (e.g. the best '
                         'epoch of the validated run)')
    ap.add_argument('--ow', action='store_true',
                    help='open-world background class: add the unmonitored '
                         'calibration half as a 96th class (4,500 train / '
                         '500 val); the eval half stays untouched')
    a = ap.parse_args()

    if a.epochs is None:
        a.epochs = 150 if a.arch == 'varcnn' else (80 if a.augment else 50)
    if a.arch == 'varcnn' and a.input not in ('dir', 'time', 'logt', 'fuse'):
        ap.error('var-cnn takes --input dir, time, logt or fuse')
    if a.arch == 'df' and a.input == 'time':
        ap.error('df takes --input dir, tik or both')

    train(a.arch, a.input, a.length, a.seed, a.augment, a.epochs,
          refit=a.refit, trunc=a.trunc, wd=a.wd, cos=a.cos,
          fold=a.fold, kfolds=a.kfolds, mix=a.mix, tscale=a.tscale,
          fine=a.fine, ow=a.ow)


if __name__ == '__main__':
    main()
