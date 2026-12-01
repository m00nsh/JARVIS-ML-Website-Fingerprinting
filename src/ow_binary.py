"""Dedicated binary (1/-1) open-world model - the assignment's literal
binary setting. mon=1, unmon=-1 (internally 0), trained directly.

Usage:  python -m src.ow_binary
"""
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import CKPT_DIR, WORK_DIR
from .data import build_df_input, get_splits, load_monitored, load_unmonitored
from .models import build_model

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
L = 5000

def main():
    torch.manual_seed(42); np.random.seed(42)
    traces, y = load_monitored()
    _, itr, iva, ite = get_splits(y)
    unmon = load_unmonitored()
    perm = np.random.default_rng(42).permutation(len(unmon))
    calib, ne = perm[:5000], perm[5000:]
    u_tr, u_va = calib[:4500], calib[4500:]
    te_half = np.random.default_rng(42).permutation(len(ite))[1900:]

    X_m = build_df_input([traces[i] for i in np.r_[itr, iva, ite]], 'tik', L)
    n_tr, n_va = len(itr), len(iva)
    X_u = build_df_input([unmon[i] for i in np.r_[u_tr, u_va, ne]], 'tik', L)

    Xtr = np.vstack([X_m[:n_tr], X_u[:4500]])
    ytr = np.r_[np.ones(n_tr), np.zeros(4500)].astype(np.int64)
    Xva = np.vstack([X_m[n_tr:n_tr + n_va], X_u[4500:5000]])
    yva = np.r_[np.ones(n_va), np.zeros(500)].astype(np.int64)

    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                    batch_size=128, shuffle=True, num_workers=2,
                    pin_memory=True, persistent_workers=True)
    model = build_model('df', 'tik', L, n_classes=2).to(DEV)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.Adamax(model.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)

    @torch.no_grad()
    def score(X, bs=256):
        model.eval(); out = []
        for s in range(0, len(X), bs):
            p = torch.softmax(model(torch.from_numpy(X[s:s + bs]).to(DEV)).float(), 1)
            out.append(p[:, 1].cpu().numpy())
        return np.concatenate(out)

    t0 = time.time()
    for ep in range(50):
        model.train()
        for xb, yb in dl:
            opt.zero_grad(set_to_none=True)
            crit(model(xb.to(DEV, non_blocking=True)),
                 yb.to(DEV, non_blocking=True)).backward()
            opt.step()
        sched.step()
        if ep % 10 == 0 or ep == 49:
            sv = score(Xva)
            acc = ((sv >= 0.5).astype(int) == yva).mean()
            print(f'ep{ep:02d} val bin-acc={acc:.2%} ({time.time()-t0:.0f}s)',
                  flush=True)

    s_pos = score(X_m[n_tr + n_va:])            # mon test (3,800)
    s_nv = score(X_u[4500:5000])                # unmon-val 500 (tau source)
    s_ne = score(X_u[5000:])                    # n-eval 5,000
    yb = np.r_[np.ones(len(te_half)), np.zeros(len(s_ne))]
    sb = np.r_[s_pos[te_half], s_ne]
    auroc = roc_auc_score(yb, sb); aupr = average_precision_score(yb, sb)
    print(f'\n[binary DF tik]  AUROC = {auroc*100:.2f}%  AUPR = {aupr*100:.2f}%')
    for name, tau in (('argmax(0.5)', 0.5),
                      ('tau@1%FPR', np.quantile(s_nv, 0.99))):
        tpr = (s_pos[te_half] >= tau).mean()
        fpr = (s_ne >= tau).mean()
        print(f'  {name:12s} TPR = {tpr:.2%}  FPR = {fpr:.2%}')
    torch.save(model.state_dict(), CKPT_DIR / 'ow_binary_df_tik.pt')
    np.savez(WORK_DIR / 'ow_binary.npz', s_pos=s_pos, s_ne=s_ne, s_nv=s_nv,
             te_half=te_half, auroc=auroc, aupr=aupr)
    print(f'saved {WORK_DIR / "ow_binary.npz"}')

if __name__ == '__main__':
    main()
