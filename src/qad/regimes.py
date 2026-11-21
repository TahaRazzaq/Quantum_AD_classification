"""Notebook 03: searching for a regime in which quantum models beat classical ones.

Quantum models and their classical counterparts
-----------------------------------------------
Deep-learning idea          quantum version (FlexVQC)                  classical counterpart (TorchMLP / Fourier)
depth                       more variational layers L                  more hidden layers d
input re-injection          data re-uploading before every layer       input concatenated to every hidden layer
weight sharing              one layer's parameters repeated L times    one hidden layer applied d times
fixed feature map           (the VQC is a trig. polynomial in theta)   logistic regression on Fourier features

Re-uploading variants (theta = encoded feature, e.g. `half`: (z+3)*pi/6 in [0, pi]):
  once   : RY(theta) before layer 1 only                      spectrum: frequencies {0, 1}
  full   : RY(theta) before every layer                       frequencies {0, ..., L}  (more expressive)
  split  : RY(theta / L) before every layer                   frequencies {0, 1/L, ..., 1}
           (re-uploading WITHOUT raising the bandwidth: total rotation equals one upload)
  + `train_scale`: angle_l = a_l * theta + c_l per qubit, trainable (Perez-Salinas et al. 2020)

Kernels: projected quantum kernel (Huang et al. 2021) on single-qubit Bloch vectors of the
ZZ feature-map state, k = exp(-beta * sum_i ||b_i(x) - b_i(x')||^2), with a no-entanglement
control (product state, classically computable).

Everything here works on the preprocessed, clipped z-scores from runner.prepare().
"""
from __future__ import annotations

import itertools
import math
import time

import numpy as np
import pennylane as qml
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from . import classical, quantum
from .evaluation import safe_auc, youden_threshold, metrics

torch.set_default_dtype(torch.float64)


# =============================================================== quantum: flexible VQC
class FlexVQC(torch.nn.Module):
    def __init__(self, n, L, encoding="half", upload="once", train_scale=False, tie=False, seed=0):
        super().__init__()
        assert upload in ("once", "full", "split")
        g = torch.Generator().manual_seed(seed)
        self.n, self.L, self.encoding, self.upload, self.tie = n, L, encoding, upload, tie
        self.train_scale = train_scale and upload != "once"
        self.w = torch.nn.Parameter(0.1 * torch.randn(1 if tie else L, n, 3, generator=g))
        n_up = 1 if upload == "once" else L
        s0 = 1.0 / L if upload == "split" else 1.0
        if self.train_scale:
            k = 1 if tie else n_up
            self.a = torch.nn.Parameter(torch.full((k, n), s0))
            self.c = torch.nn.Parameter(torch.zeros(k, n))
        else:
            self.register_buffer("a", torch.full((1, n), s0))
            self.register_buffer("c", torch.zeros(1, n))
        self.head = torch.nn.Linear(n, 1)
        dev = qml.device("default.qubit", wires=n)
        ups = [0] if upload == "once" else list(range(L))

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(ang, w):                     # ang: (n_up, B, n)
            for l in range(L):
                if l in ups:
                    qml.AngleEmbedding(ang[ups.index(l)], wires=range(n), rotation="Y")
                r = (l % (n - 1)) + 1
                qml.StronglyEntanglingLayers(w[0 if tie else l][None], wires=range(n), ranges=[r])
            return [qml.expval(qml.PauliZ(i)) for i in range(n)]
        self.circuit, self.n_up = circuit, n_up

    def angles(self, X):
        th = quantum.encode(X, self.encoding)                 # (B, n)
        a = self.a if self.a.shape[0] == self.n_up else self.a.expand(self.n_up, -1)
        c = self.c if self.c.shape[0] == self.n_up else self.c.expand(self.n_up, -1)
        return a[:, None, :] * th[None] + c[:, None, :]       # (n_up, B, n)

    def forward(self, X):
        z = torch.stack(self.circuit(self.angles(X), self.w), -1)
        return self.head(z).squeeze(-1)


# =============================================================== classical: torch MLPs
class TorchMLP(torch.nn.Module):
    """d hidden tanh layers of width h. reinject: every hidden layer after the first also
    sees the raw input (classical analogue of re-uploading). tie: hidden layers 2..d share
    one weight matrix (analogue of parameter repetition)."""

    def __init__(self, n, d, h, reinject=False, tie=False, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.d, self.reinject, self.tie = d, reinject, tie
        self.inp = torch.nn.Linear(n, h)
        k = h + n if reinject else h
        n_hid = 0 if d == 1 else (1 if tie else d - 1)
        self.hid = torch.nn.ModuleList([torch.nn.Linear(k, h) for _ in range(n_hid)])
        self.out = torch.nn.Linear(h, 1)

    def forward(self, X):
        x = torch.as_tensor(X, dtype=torch.float64)
        h = torch.tanh(self.inp(x))
        for i in range(self.d - 1):
            lay = self.hid[0 if self.tie else i]
            h = torch.tanh(lay(torch.cat([h, x], -1) if self.reinject else h))
        return self.out(h).squeeze(-1)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def mlp_width_for(n, d, budget, reinject=False, tie=False):
    """Width whose parameter count is closest to `budget`."""
    return min(range(1, 64), key=lambda h: abs(n_params(TorchMLP(n, d, h, reinject, tie)) - budget))


# =============================================================== shared training loop
def train_torch(m, Xtr, ytr, Xva, yva, lr=0.05, epochs=60, batch=64, patience=12, seed=0,
                min_steps=300):
    """Adam on class-weighted BCE, early stopping on validation AUC (as in notebook 01).
    For small training sets the epoch budget is raised so every model gets >= min_steps updates."""
    torch.manual_seed(seed)
    batch = min(batch, len(Xtr))
    steps = math.ceil(len(Xtr) / batch)
    epochs = max(epochs, math.ceil(min_steps / steps))
    patience = max(patience, epochs // 5)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    ytr_t = torch.as_tensor(ytr, dtype=torch.float64)
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float64)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    rng = np.random.default_rng(seed)
    best, state, bad, t0 = -np.inf, None, 0, time.time()
    for ep in range(epochs):
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = lossf(m(Xtr[b]), ytr_t[b])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            a = safe_auc(yva, m(Xva).numpy())
        if a > best + 1e-4:
            best, bad, state = a, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state)
    m.eval()
    score = lambda Z: m(Z).detach().numpy()
    return score, {"val_auc": best, "epochs": ep + 1, "train_time": time.time() - t0, "n_params": n_params(m)}


# =============================================================== Fourier surrogates
def fourier_feats(X, encoding, omegas):
    th = quantum.encode(X, encoding).numpy()                  # (B, n)
    ph = th @ omegas.T                                        # (B, D)
    return np.concatenate([np.cos(ph), np.sin(ph)], 1)


def fourier_omegas(n, K, spectrum, D=None, seed=0):
    """Frequency vectors of a trig. polynomial in theta.
    separable: k * e_i for k = 1..K (no feature interactions);
    full     : every vector in {-K..K}^n up to sign (the whole spectrum of a K-upload circuit);
    rff      : D vectors sampled from that spectrum (random-Fourier-feature surrogate,
               Landman et al. 2022)."""
    if spectrum == "separable":
        return np.array([k * np.eye(n)[i] for k in range(1, K + 1) for i in range(n)])
    allw = np.array([w for w in itertools.product(range(-K, K + 1), repeat=n)
                     if any(w) and next(x for x in w if x) > 0], dtype=float)
    if spectrum == "full":
        return allw
    rng = np.random.default_rng(seed)
    return allw[rng.choice(len(allw), D, replace=False)]


def fit_fourier(Xtr, ytr, Xva, yva, K=1, spectrum="separable", D=35, encoding="half", seed=0):
    om = fourier_omegas(Xtr.shape[1], K, spectrum, D, seed)
    Ftr, Fva = fourier_feats(Xtr, encoding, om), fourier_feats(Xva, encoding, om)
    best, t0 = (-np.inf, None), time.time()
    for C in [0.01, 0.1, 1, 10]:
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(Ftr, ytr)
        a = safe_auc(yva, lr.decision_function(Fva))
        if a > best[0]:
            best = (a, lr)
    a, lr = best
    score = lambda Z: lr.decision_function(fourier_feats(Z, encoding, om))
    return score, {"val_auc": a, "train_time": time.time() - t0, "n_params": Ftr.shape[1] + 1,
                   "hparams": {"C": lr.C}}


# =============================================================== projected quantum kernel
def zz_bloch(X, gamma=1.0, reps=2, input_map="arctan", entangle=True):
    """Single-qubit Bloch vectors (<X_i>, <Y_i>, <Z_i>) of the ZZ feature-map state, shape (B, n, 3)."""
    n = X.shape[1]
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def fm(x):
        for _ in range(reps):
            for i in range(n):
                qml.Hadamard(wires=i)
                qml.RZ(2.0 * x[..., i], wires=i)
            if entangle:
                for i in range(n):
                    for j in range(i + 1, n):
                        qml.IsingZZ(2.0 * (np.pi - x[..., i]) * (np.pi - x[..., j]), wires=[i, j])
        return [qml.expval(P(i)) for i in range(n) for P in (qml.PauliX, qml.PauliY, qml.PauliZ)]

    z = np.asarray(X)
    x = gamma * (2 * (np.pi / 2 + np.arctan(z)) if input_map == "arctan" else (z + 3.0) / 6.0 * 2 * np.pi)
    out = np.stack([np.asarray(o) for o in fm(x)], -1)
    return out.reshape(len(z), n, 3)


def _sqdist(A, B):
    A, B = A.reshape(len(A), -1), B.reshape(len(B), -1)
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)


PQK_GRID = {"gamma": [0.05, 0.1, 0.2, 0.5, 1.0], "beta": [0.25, 0.5, 1, 2, 4], "C": [0.1, 1, 10]}


def fit_pqk(Xtr, ytr, Xva, yva, reps=2, input_map="arctan", entangle=True, grid=PQK_GRID):
    """beta is relative to the mean squared Bloch distance on the training set."""
    best, t0 = (-np.inf, None), time.time()
    for g in grid["gamma"]:
        Btr, Bva = zz_bloch(Xtr, g, reps, input_map, entangle), zz_bloch(Xva, g, reps, input_map, entangle)
        Dtr, Dva = _sqdist(Btr, Btr), _sqdist(Bva, Btr)
        s = Dtr.mean() + 1e-12
        for b0 in grid["beta"]:
            Ktr, Kva = np.exp(-b0 / s * Dtr), np.exp(-b0 / s * Dva)
            for C in grid["C"]:
                svm = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr)
                a = safe_auc(yva, svm.decision_function(Kva))
                if a > best[0]:
                    best = (a, dict(gamma=g, beta=b0 / s, C=C, svm=svm, Btr=Btr))
    a, p = best

    def score(Z):
        Bz = zz_bloch(Z, p["gamma"], reps, input_map, entangle)
        return p["svm"].decision_function(np.exp(-p["beta"] * _sqdist(Bz, p["Btr"])))
    return score, {"val_auc": a, "train_time": time.time() - t0,
                   "n_params": int(p["svm"].n_support_.sum()) + 1,
                   "hparams": {"gamma": p["gamma"], "beta_rel": p["beta"] * s, "C": p["C"]}}


# =============================================================== one run
def subsample(X, y, ids, n_train, rep):
    """Stratified subsample of train to n_train and of val to max(20, n_train // 2)."""
    X, y, ids = dict(X), dict(y), dict(ids)
    for role, n in [("train", n_train), ("val", max(20, n_train // 2))]:
        if n < len(y[role]):
            idx, _ = train_test_split(np.arange(len(y[role])), train_size=n, stratify=y[role],
                                      random_state=1000 + rep)
            X[role], y[role], ids[role] = X[role][idx], y[role][idx], ids[role][idx]
    return X, y, ids


def fit_model(spec, Xtr, ytr, Xva, yva, seed):
    """spec = dict(kind=..., **options). Returns (score_fn, info)."""
    s = dict(spec)
    kind = s.pop("kind")
    n = Xtr.shape[1]
    if kind == "vqc":
        lr = s.pop("lr", 0.05)
        m = FlexVQC(n, seed=seed, **s)
        return train_torch(m, Xtr, ytr, Xva, yva, lr=lr, seed=seed)
    if kind == "mlp_t":                                  # torch MLP, lr picked on validation
        best = (-np.inf, None)
        for lr in s.pop("lrs", [0.01, 0.05]):
            m = TorchMLP(n, seed=seed, **s)
            sc, info = train_torch(m, Xtr, ytr, Xva, yva, lr=lr, seed=seed)
            if info["val_auc"] > best[0]:
                best = (info["val_auc"], (sc, info | {"hparams": {"lr": lr}}))
        return best[1]
    if kind == "fourier":
        return fit_fourier(Xtr, ytr, Xva, yva, seed=seed, **s)
    if kind == "pqk":
        return fit_pqk(Xtr, ytr, Xva, yva, **s)
    if kind == "qsvm":
        m, info = quantum.fit_qsvm(Xtr, ytr, Xva, yva, seed=seed, **s)
        return (lambda Z: quantum.qsvm_score(m, Z)), info
    if kind in ("logreg", "rbf_svm", "mlp"):
        hidden = classical.mlp_hidden_for(n, 71) if kind == "mlp" else None
        m, info = classical.fit_select(kind, Xtr, ytr, Xva, yva, seed=seed, hidden=hidden)
        return (lambda Z: classical.score(m, Z)), info
    raise KeyError(kind)


def run(name, spec, family, split, seed, X, y, ids, n_train=None, rep=None):
    """Fit one model on one prepared fold; return (row, predictions)."""
    torch.set_num_threads(1)
    rep = seed if rep is None else rep
    if n_train:
        X, y, ids = subsample(X, y, ids, n_train, rep)
    score, info = fit_model(spec, X["train"], y["train"], X["val"], y["val"], seed=rep)
    s = {k: np.asarray(score(X[k])) for k in ["val", "test_id", "test_ood"]}
    thr = youden_threshold(y["val"], s["val"])
    mid, mood = metrics(y["test_id"], s["test_id"], thr), metrics(y["test_ood"], s["test_ood"], thr)
    row = dict(model=name, family=family, split=split, seed=seed, rep=rep,
               n_train=len(y["train"]), n_val=len(y["val"]), val_auc=info["val_auc"],
               auc_id=mid["auc"], auc_ood=mood["auc"], gap=mid["auc"] - mood["auc"],
               bacc_id=mid["bacc"], bacc_ood=mood["bacc"], n_params=info["n_params"],
               train_time=info["train_time"], hparams=str(info.get("hparams", "")))
    preds = {k: (ids[k], y[k], s[k]) for k in ["test_id", "test_ood"]}
    return row, preds


# =============================================================== paired subject bootstrap
def bootstrap_diff(predsA, predsB, role="test_ood", n_boot=2000, seed=0):
    """CI of mean_over_runs[AUC(A) - AUC(B)] on `role`. predsA/B: lists (one per run, same
    order) of preds dicts from run(). Test subjects are resampled jointly for A and B within each
    run (they share the test set), so the CI reflects subject sampling plus run variance."""
    rng = np.random.default_rng(seed)
    from sklearn.metrics import roc_auc_score
    runs = []
    for pa, pb in zip(predsA, predsB):
        ida, ya, sa = pa[role]
        idb, yb, sb = pb[role]
        assert np.array_equal(ida, idb)
        runs.append((ya, sa, sb))
    point = np.mean([roc_auc_score(y, a) - roc_auc_score(y, b) for y, a, b in runs])
    res = np.empty(n_boot)
    for i in range(n_boot):
        d = []
        for y, a, b in runs:
            j = rng.integers(0, len(y), len(y))
            if 0 < y[j].sum() < len(j):
                d.append(roc_auc_score(y[j], a[j]) - roc_auc_score(y[j], b[j]))
        res[i] = np.mean(d)
    lo, hi = np.percentile(res, [2.5, 97.5])
    return point, lo, hi
