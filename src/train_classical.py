"""Classical-ML branch: compare every model family from slide 16, and build
the stacking ensemble whose probabilities join the final blend.

Usage:
    python -m src.train_classical --mode compare   # 8 families, one table
    python -m src.train_classical --mode stack     # 6-model stacking
"""
import argparse
import time

import lightgbm as lgb
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import CACHE_DIR, N_CLASSES, N_JOBS, PROBS_DIR, SEED
from .data import get_splits


def _load():
    d = np.load(CACHE_DIR / 'mon_features.npz')
    X, y = d['X'], d['y']
    train_full, _, _, test = get_splits(y)
    return X, y, train_full, test


def compare():
    """One representative model per family from slide 16."""
    X, y, itr, ite = _load()
    Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
    print(f'train {Xtr.shape}, test {Xte.shape}, classes {len(np.unique(y))}')

    models = {
        'LogisticRegression': make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, C=1.0, n_jobs=N_JOBS)),
        'GaussianNB': make_pipeline(StandardScaler(), GaussianNB()),
        'SVM-RBF': make_pipeline(
            StandardScaler(), SVC(C=100, gamma='scale', kernel='rbf')),
        'DecisionTree': DecisionTreeClassifier(random_state=SEED),
        'RandomForest': RandomForestClassifier(
            n_estimators=500, n_jobs=N_JOBS, random_state=SEED),
        'ExtraTrees': ExtraTreesClassifier(
            n_estimators=500, n_jobs=N_JOBS, random_state=SEED),
        'LightGBM': lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.1, num_leaves=63,
            n_jobs=N_JOBS, random_state=SEED, verbose=-1),
        'kNN(k=3)': make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=3, n_jobs=N_JOBS)),
        'MLP(512,256)': make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(512, 256), max_iter=300,
                          early_stopping=True, n_iter_no_change=15,
                          random_state=SEED)),
    }
    for name, m in models.items():
        t0 = time.time()
        m.fit(Xtr, ytr)
        acc = accuracy_score(yte, m.predict(Xte))
        print(f'{name:22s} acc={acc * 100:6.2f}%  ({time.time() - t0:.0f}s)')

    # Clustering is unsupervised: map each cluster to its majority label.
    t0 = time.time()
    sc = StandardScaler().fit(Xtr)
    km = KMeans(n_clusters=N_CLASSES, n_init=10, random_state=SEED).fit(
        sc.transform(Xtr))
    lab = np.zeros(N_CLASSES, dtype=int)
    for c in range(N_CLASSES):
        members = ytr[km.labels_ == c]
        lab[c] = np.bincount(members).argmax() if len(members) else 0
    acc = accuracy_score(yte, lab[km.predict(sc.transform(Xte))])
    print(f'{"KMeans+majority":22s} acc={acc * 100:6.2f}%  ({time.time() - t0:.0f}s)')


def stack():
    """Six base models -> logistic-regression meta-learner.

    Saves the mean base-model probabilities for the validation and test
    splits so the final ensemble can treat the whole stack as one candidate.
    """
    X, y, itr, ite = _load()
    _, _, iva, _ = get_splits(y)
    Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]

    base = {
        'rf': RandomForestClassifier(n_estimators=1000, max_features='sqrt',
                                     n_jobs=N_JOBS, random_state=SEED),
        'et': ExtraTreesClassifier(n_estimators=1000, max_features='sqrt',
                                   n_jobs=N_JOBS, random_state=SEED),
        'lgbm': lgb.LGBMClassifier(n_estimators=800, learning_rate=0.06,
                                   num_leaves=63, colsample_bytree=0.7,
                                   subsample=0.9, subsample_freq=1,
                                   n_jobs=N_JOBS, random_state=SEED, verbose=-1),
        'svm': make_pipeline(MinMaxScaler((-1, 1)),
                             SVC(C=128, gamma=0.03125, probability=True,
                                 cache_size=2000, random_state=SEED)),
        'mlp': make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(1024, 512),
                                           alpha=1e-4, max_iter=400,
                                           early_stopping=True,
                                           n_iter_no_change=20,
                                           random_state=SEED)),
        'knn': make_pipeline(StandardScaler(),
                             KNeighborsClassifier(n_neighbors=5,
                                                  weights='distance',
                                                  n_jobs=N_JOBS)),
    }

    oof, tst = [], []
    for name, m in base.items():
        t0 = time.time()
        p_oof = cross_val_predict(m, Xtr, ytr, cv=5, method='predict_proba',
                                  n_jobs=1)
        m.fit(Xtr, ytr)
        p_te = m.predict_proba(Xte)
        print(f'{name:5s} test acc={accuracy_score(yte, p_te.argmax(1)) * 100:6.2f}%'
              f'  ({time.time() - t0:.0f}s)', flush=True)
        oof.append(p_oof)
        tst.append(p_te)

    Z_tr, Z_te = np.hstack(oof), np.hstack(tst)
    meta = LogisticRegression(max_iter=3000, C=1.0, n_jobs=N_JOBS).fit(Z_tr, ytr)
    print(f'STACKING (LR meta) test acc = '
          f'{accuracy_score(yte, meta.predict(Z_te)) * 100:.2f}%')
    print(f'SOFT VOTE          test acc = '
          f'{accuracy_score(yte, np.mean(tst, axis=0).argmax(1)) * 100:.2f}%')

    # Validation probabilities come from the out-of-fold predictions, which
    # are the only unbiased estimates available for rows the models trained on.
    pos = {v: k for k, v in enumerate(itr)}
    rows = np.array([pos[j] for j in iva])
    val_probs = np.stack(oof, axis=1)[rows].mean(axis=1)
    np.savez(PROBS_DIR / 'classical.npz',
             val_probs=val_probs, test_probs=np.mean(tst, axis=0),
             names=list(base.keys()))
    print(f'saved {PROBS_DIR / "classical.npz"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['compare', 'stack'], required=True)
    a = ap.parse_args()
    compare() if a.mode == 'compare' else stack()


if __name__ == '__main__':
    main()
