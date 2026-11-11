"""Classical baselines, tuned on the source-domain validation split."""
from __future__ import annotations

import itertools
import time

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from .evaluation import safe_auc


def mlp_hidden_for(n_in: int, target_params: int) -> int:
    """Hidden width h of an n_in-h-1 MLP whose parameter count is closest to target."""
    return int(min(range(1, 200), key=lambda h: abs(mlp_params(n_in, h) - target_params)))


def mlp_params(n_in: int, h: int) -> int:
    return n_in * h + h + h + 1


def _score(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


GRIDS = {
    "majority": {},
    "logreg": {"C": [0.01, 0.1, 1, 10]},
    "rbf_svm": {"C": [0.1, 1, 10], "gamma": ["scale", 0.03, 0.1, 0.3]},
    "mlp": {"alpha": [1e-4, 1e-2, 1e-1], "learning_rate_init": [1e-3, 1e-2]},
}


def build(name, seed, n_in=None, hidden=None, **p):
    if name == "majority":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return LogisticRegression(class_weight="balanced", max_iter=2000, **p)
    if name == "rbf_svm":
        return SVC(kernel="rbf", class_weight="balanced", **p)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(hidden,), activation="tanh",
                             max_iter=2000, early_stopping=False, random_state=seed, **p)
    raise KeyError(name)


def n_params(name, model, n_in, hidden=None):
    if name == "logreg":
        return n_in + 1
    if name == "mlp":
        return mlp_params(n_in, hidden)
    if name == "rbf_svm":
        return int(model.n_support_.sum()) + 1   # dual coefficients + bias
    return 0


def fit_select(name, Xtr, ytr, Xva, yva, seed=0, hidden=None):
    """Grid-search on validation AUC; returns the fitted best model and info."""
    grid = GRIDS[name]
    keys = list(grid)
    best = (-np.inf, None, None)
    t0 = time.time()
    for vals in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
        p = dict(zip(keys, vals))
        m = build(name, seed, hidden=hidden, **p).fit(Xtr, ytr)
        a = safe_auc(yva, _score(m, Xva)) if name != "majority" else 0.5
        if a > best[0]:
            best = (a, m, p)
    a, m, p = best
    return m, {"val_auc": a, "hparams": p, "train_time": time.time() - t0,
               "n_params": n_params(name, m, Xtr.shape[1], hidden)}


def score(model, X):
    return _score(model, X)
