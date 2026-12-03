"""Notebook 05: do learnable encoding parameters help a quantum model under scanner shift?

Design: (learnable vs fixed encoding) x (shift augmentation: none, sigma = 0.5, 1.0), for quantum models and their
classical counterparts. Pure domain generalization: no target data is used anywhere.

Learnable parameters
  VQC / reup-split (`learn_enc`): angle = a * theta(z) + c per qubit (and per upload layer for reup-split); a=1, c=0 at
      init, so at init the model is the fixed-encoding circuit. Notebook 03 tested this for reup-split only (no augmentation).
  QKA (trainable quantum kernel, Hubregtsen et al. 2022): ZZ feature map (1 rep, arctan map) with per-feature scale w and
      offset b, plus a trainable RY(theta_i) after the data rotation; trained by centred kernel-target alignment (KTA).
      Init: w = the fixed QSVM's validation-selected gamma, b = theta = 0, i.e. exactly the fixed QSVM r1-arctan kernel.
  Classical counterpart of QKA: ARD-RBF, k = exp(-sum_i l_i (x_i - x'_i)^2), per-feature l_i trained by the same KTA.
  Classical counterpart of the VQC: MLP (~71 params). A learnable input affine is redundant for an MLP (absorbed by the
      first layer), so it has no learnable/fixed split.

Shift augmentation ("virtual scanners", cf. the virtual imaging domains of Xia & Wang 2026)
  The 5 ROI z-scores get an additive offset delta ~ N(0, sigma^2 I) drawn per virtual scanner; each sample in a batch is
  assigned to one of V=4 virtual scanners, then re-clipped to [-3, 3]. Direction-agnostic on purpose: the measured 3T
  shift comes from paired subjects who are test data. Torch models: fresh scanners every batch. Kernel / sklearn
  models: training set + M=4 shifted copies (one virtual scanner each). Validation (model selection, early stopping)
  stays un-augmented source data.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pennylane as qml
import torch
from sklearn.svm import SVC

from . import classical, quantum, regimes as R
from .adapt import ROI_IDX
from .evaluation import safe_auc

torch.set_default_dtype(torch.float64)
V_SCANNERS, M_COPIES, CLIP = 4, 4, 3.0
QGRID = {"gamma": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], "C": [0.1, 1, 10]}
SIGMAS = [0.0, 0.5, 1.0]

# name -> (kind, options, family, learnable?)
MODELS = {
    "logreg":                 ("logreg", {}, "Classical", False),
    "MLP (≈71)":              ("mlp", {}, "Classical", False),
    "RBF-SVM":                ("rbf_svm", {}, "Classical", False),
    "ARD-RBF (KTA)":          ("ard", {}, "Classical", True),
    "VQC half":               ("vqc", {"upload": "once", "learn": False}, "Quantum", False),
    "VQC half + learn-enc":   ("vqc", {"upload": "once", "learn": True}, "Quantum", True),
    "reup-split":             ("vqc", {"upload": "split", "learn": False}, "Quantum", False),
    "reup-split + learn-enc": ("vqc", {"upload": "split", "learn": True}, "Quantum", True),
    "QSVM r1-arctan":         ("qsvm", {}, "Quantum", False),
    "QKA (trainable kernel)": ("qka", {}, "Quantum", True),
}


# =============================================================== augmentation
def shift_batch(X, sigma, rng, V=V_SCANNERS):
    X = np.array(X, dtype=float, copy=True)
    if sigma <= 0:
        return X
    D = rng.normal(0, sigma, (V, len(ROI_IDX)))
    v = rng.integers(0, V, len(X))
    X[:, ROI_IDX] += D[v]
    return np.clip(X, -CLIP, CLIP)


def shift_dataset(X, y, sigma, rng, M=M_COPIES):
    if sigma <= 0:
        return X, y
    Xs = [X]
    for _ in range(M):
        Z = X.copy()
        Z[:, ROI_IDX] += rng.normal(0, sigma, len(ROI_IDX))
        Xs.append(np.clip(Z, -CLIP, CLIP))
    return np.vstack(Xs), np.tile(y, M + 1)


# =============================================================== torch models
def make_vqc(n, upload, learn, seed, L=3):
    m = R.FlexVQC(n, L, encoding="half", upload=upload, seed=seed)
    if learn:                                   # learnable a, c for every upload layer (encode-once included)
        a0, c0 = m.a.expand(m.n_up, -1).clone(), m.c.expand(m.n_up, -1).clone()
        del m._buffers["a"], m._buffers["c"]
        m.a, m.c = torch.nn.Parameter(a0), torch.nn.Parameter(c0)
    return m


def train_torch_aug(m, Xtr, ytr, Xva, yva, sigma, lr=0.05, epochs=60, batch=64, patience=12, seed=0, min_steps=300):
    """regimes.train_torch plus per-batch virtual-scanner augmentation (validation un-augmented)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7)
    batch = min(batch, len(Xtr))
    epochs = max(epochs, math.ceil(min_steps / math.ceil(len(Xtr) / batch)))
    patience = max(patience, epochs // 5)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    yt = torch.as_tensor(ytr, dtype=torch.float64)
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float64)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    best, state, bad, t0 = -np.inf, None, 0, time.time()
    for ep in range(epochs):
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            loss = lossf(m(shift_batch(Xtr[b], sigma, rng)), yt[b])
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
    return (lambda Z: m(Z).detach().numpy()), {"val_auc": best, "epochs": ep + 1, "train_time": time.time() - t0,
                                               "n_params": R.n_params(m)}


# =============================================================== trainable kernels
def centred_kta(K, y):
    n = K.shape[0]
    H = torch.eye(n) - 1.0 / n
    Kc = H @ K @ H
    Y = torch.outer(y, y)
    return (Kc * Y).sum() / (Kc.norm() * Y.norm() + 1e-12)


class QKA(torch.nn.Module):
    def __init__(self, n, gamma):
        super().__init__()
        self.n = n
        self.w = torch.nn.Parameter(torch.full((n,), float(gamma)))
        self.b = torch.nn.Parameter(torch.zeros(n))
        self.th = torch.nn.Parameter(torch.zeros(n))
        dev = qml.device("default.qubit", wires=n)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def fm(x, th):                        # x: (B, n) angles
            for i in range(n):
                qml.Hadamard(wires=i)
                qml.RZ(2.0 * x[:, i], wires=i)
                qml.RY(th[i], wires=i)
            for i in range(n):
                for j in range(i + 1, n):
                    qml.IsingZZ(2.0 * (np.pi - x[:, i]) * (np.pi - x[:, j]), wires=[i, j])
            return qml.state()
        self.fm = fm

    def states(self, X):
        z = torch.as_tensor(X, dtype=torch.float64)
        x = self.w * 2 * (np.pi / 2 + torch.atan(z)) + self.b     # = fixed QSVM arctan map when w=gamma, b=0
        return self.fm(x, self.th)

    def kernel(self, XA, XB=None):
        SA = self.states(XA)
        SB = SA if XB is None else self.states(XB)
        return torch.abs(SA.conj() @ SB.T) ** 2


class ARD(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.log_l = torch.nn.Parameter(torch.full((n,), math.log(1.0 / n)))

    def kernel(self, XA, XB=None):
        A = torch.as_tensor(XA, dtype=torch.float64) * torch.exp(0.5 * self.log_l)
        B = A if XB is None else torch.as_tensor(XB, dtype=torch.float64) * torch.exp(0.5 * self.log_l)
        d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T
        return torch.exp(-d.clamp_min(0))


def train_kta(km, Xtr, ytr, sigma, steps=150, batch=64, lr=0.05, seed=0):
    """Maximize centred KTA on class-balanced minibatches (augmented with virtual scanners if sigma > 0)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 11)
    opt = torch.optim.Adam(km.parameters(), lr=lr)
    pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
    h = batch // 2
    for _ in range(steps):
        b = np.concatenate([rng.choice(pos, min(h, len(pos)), replace=False),
                            rng.choice(neg, min(h, len(neg)), replace=False)])
        Xb = shift_batch(Xtr[b], sigma, rng)
        yb = torch.as_tensor(2.0 * ytr[b] - 1.0)
        loss = -centred_kta(km.kernel(Xb), yb)
        opt.zero_grad(); loss.backward(); opt.step()
    return km


def fit_svm_precomputed(Ktr, ytr, Kva, yva):
    best = (-np.inf, None)
    for C in [0.1, 1, 10]:
        svm = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr)
        a = safe_auc(yva, svm.decision_function(Kva))
        if a > best[0]:
            best = (a, svm)
    return best


# =============================================================== fit one model
def fit(name, sigma, X, y, seed):
    kind, opt, _, _ = MODELS[name]
    n = X["train"].shape[1]
    rng = np.random.default_rng(seed + 101)
    extra = {}
    if kind == "vqc":
        m = make_vqc(n, opt["upload"], opt["learn"], seed)
        score, info = train_torch_aug(m, X["train"], y["train"], X["val"], y["val"], sigma, seed=seed)
        if opt["learn"]:
            extra = {"enc_a": m.a.detach().numpy().round(3).tolist(), "enc_c": m.c.detach().numpy().round(3).tolist()}
        return score, info, extra
    if kind == "mlp":
        best = None
        for lr in [0.01, 0.05]:
            m = R.TorchMLP(n, d=1, h=R.mlp_width_for(n, 1, 71), seed=seed)
            sc, info = train_torch_aug(m, X["train"], y["train"], X["val"], y["val"], sigma, lr=lr, seed=seed)
            if best is None or info["val_auc"] > best[1]["val_auc"]:
                best = (sc, info | {"hparams": {"lr": lr}}, {})
        return best
    Xa, ya = shift_dataset(X["train"], y["train"], sigma, rng)
    if kind in ("logreg", "rbf_svm"):
        m, info = classical.fit_select(kind, Xa, ya, X["val"], y["val"], seed=seed)
        return (lambda Z: classical.score(m, Z)), info, {}
    if kind == "qsvm":
        q, info = quantum.fit_qsvm(Xa, ya, X["val"], y["val"], seed=seed, grid=QGRID, reps=1, input_map="arctan")
        return (lambda Z: quantum.qsvm_score(q, Z)), info, {}
    if kind in ("qka", "ard"):
        t0 = time.time()
        if kind == "qka":
            _, qi = quantum.fit_qsvm(X["train"], y["train"], X["val"], y["val"], seed=seed, grid=QGRID,
                                     reps=1, input_map="arctan")
            km = QKA(n, qi["hparams"]["gamma"])
        else:
            km = ARD(n)
        train_kta(km, X["train"], y["train"], sigma, seed=seed)
        with torch.no_grad():
            Ktr = km.kernel(Xa).numpy()
            Kva = km.kernel(X["val"], Xa).numpy()
            a, svm = fit_svm_precomputed(Ktr, ya, Kva, y["val"])

        def score(Z):
            with torch.no_grad():
                return svm.decision_function(km.kernel(Z, Xa).numpy())
        if kind == "qka":
            extra = {"w": km.w.detach().numpy().round(3).tolist(), "b": km.b.detach().numpy().round(3).tolist(),
                     "theta": km.th.detach().numpy().round(3).tolist()}
        else:
            extra = {"l": torch.exp(km.log_l).detach().numpy().round(4).tolist()}
        return score, {"val_auc": a, "train_time": time.time() - t0, "n_params": sum(p.numel() for p in km.parameters()),
                       "hparams": {"C": svm.C}}, extra
    raise KeyError(kind)


def run_job(name, sigma, split, seed, X, y, ids):
    torch.set_num_threads(1)
    t0 = time.time()
    score, info, extra = fit(name, sigma, X, y, seed)
    s = {k: np.asarray(score(X[k])) for k in ["test_id", "test_ood"]}
    kind, _, family, learn = MODELS[name]
    row = dict(model=name, kind=kind, family=family, learnable=learn, sigma=sigma, split=split, seed=seed,
               val_auc=info["val_auc"], auc_id=safe_auc(y["test_id"], s["test_id"]),
               auc_ood=safe_auc(y["test_ood"], s["test_ood"]), n_params=info.get("n_params"),
               time=time.time() - t0, **extra)
    row["gap"] = row["auc_id"] - row["auc_ood"]
    preds = {k: (ids[k], y[k], s[k]) for k in ["test_id", "test_ood"]}
    return row, preds


def grid_job(name, sigma, split, data_seed, X, y, ids, n_train=None, rep=None):
    """Module-level grid worker (spawned workers cannot unpickle notebook-defined functions)."""
    if n_train:
        X, y, ids = R.subsample(X, y, ids, n_train, rep)
    seed = data_seed if rep is None else rep
    row, p = run_job(name, sigma, split, seed, X, y, ids)
    return row | {"N": n_train or "full", "rep": seed, "data_seed": data_seed}, p
