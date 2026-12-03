"""Notebook 04: can quantum models close their own domain gap with target-domain information?

Two adaptation regimes, each applied identically to every quantum model and its classical counterpart.

1. Test-time standardization (TTS, unlabeled target; analogue of AdaBN in Xia & Wang 2026)
   The model is trained on the source exactly as before and is NOT changed. Only the target features
   are re-standardized with statistics from unlabeled target scans before encoding:
     erm      : target in source z-units (the setting of notebooks 01-03)
     tts_mean : z_roi -= mean of the target's z_roi                 (removes a common translation)
     tts      : z_roi = (z_roi - target mean) / target SD          (also matches the spread)
   Only the 5 ICV-normalized regional volumes are adapted. Age and sex are not scanner effects, so they
   keep the source scaler. `m_unlabeled` limits how many unlabeled target subjects estimate the stats.
   Caveat: under a population shift (FS split) the target mean also contains the change in AD prevalence
   and severity, so centering removes some disease signal too.

2. Few-shot supervised fine-tuning (k labeled target subjects; Koike-Akino et al. 2022 style)
   Starting from the source model, train on k labeled target subjects (stratified) for a fixed budget
   (no target validation set exists at this k) and evaluate on the remaining target subjects.
     offset : learn an additive shift delta on the 5 ROI inputs, model frozen (5 params). For a VQC
              this shifts every rotation angle and can cancel a translation exactly; for a linear model
              it only moves the intercept and cannot change AUC.
     head   : retrain only the readout (VQC: linear head on <Z>; MLP: output layer).
     full   : all parameters, with an L2-SP penalty toward the source weights.
     augment: kernel models (RBF-SVM, QSVM): refit the SVM with the selected hyperparameters on
              source train + the k target subjects (target sample weight W_TGT).
     target-only logistic regression on the k subjects is the "source knowledge is useless" baseline.
"""
from __future__ import annotations

import time
import zlib

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from . import classical, quantum, regimes as R
from .data import FEATURES, REGIONS
from .evaluation import safe_auc
from .preprocess import Preprocessor

torch.set_default_dtype(torch.float64)

ROI_IDX = [FEATURES.index(r[0]) for r in REGIONS]
QGRID = {"gamma": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], "C": [0.1, 1, 10]}

# name -> (kind, options, family, counterpart)
MODELS = {
    "logreg":                ("logreg", {}, "Classical"),
    "MLP (≈71)":             ("mlp", {}, "Classical"),
    "RBF-SVM":               ("rbf_svm", {}, "Classical"),
    "VQC sym":               ("vqc", {"encoding": "sym"}, "Quantum"),
    "VQC half":              ("vqc", {"encoding": "half"}, "Quantum"),
    "VQC arctan":            ("vqc", {"encoding": "arctan"}, "Quantum"),
    "QSVM r1-arctan":        ("qsvm", {"reps": 1, "input_map": "arctan"}, "Quantum"),
    "QSVM r2-linear":        ("qsvm", {"reps": 2, "input_map": "linear"}, "Quantum"),
}
TTS_MODES = ["erm", "tts_mean", "tts"]
FT = dict(steps=100, lr=0.02, l2sp=0.01)        # fixed few-shot budget, identical for all torch models
W_TGT = 5.0


# =============================================================== features
def prepare(fold):
    """Source-fitted preprocessing (identical to runner.prepare for dg='erm') plus raw target access."""
    pp = Preprocessor().fit(fold["train"][FEATURES].values)
    X = {k: pp.transform(v[FEATURES].values) for k, v in fold.items()}
    y = {k: v["y"].values for k, v in fold.items()}
    ids = {k: v["RID"].values for k, v in fold.items()}
    raw = {k: v[FEATURES].values for k, v in fold.items()}
    return X, y, ids, raw, pp


def zsrc(pp, raw):
    """Unclipped source z-scores."""
    return pp.sc.transform(pp.imp.transform(raw))


def target_transform(pp, raw_tgt, raw_ref, mode):
    if mode not in TTS_MODES:
        raise KeyError(mode)
    Z = zsrc(pp, raw_tgt)
    if mode != "erm":
        ref = zsrc(pp, raw_ref)[:, ROI_IDX]
        Z[:, ROI_IDX] -= ref.mean(0)
        if mode == "tts":
            Z[:, ROI_IDX] /= ref.std(0, ddof=1)
    return np.clip(Z, -pp.clip, pp.clip)


# =============================================================== source models
class TorchLinear(torch.nn.Module):
    def __init__(self, sk):
        super().__init__()
        self.lin = torch.nn.Linear(sk.coef_.shape[1], 1)
        with torch.no_grad():
            self.lin.weight.copy_(torch.as_tensor(sk.coef_))
            self.lin.bias.copy_(torch.as_tensor(sk.intercept_))

    def forward(self, X):
        return self.lin(torch.as_tensor(X, dtype=torch.float64)).squeeze(-1)


class Shifted(torch.nn.Module):
    """model(X + delta), delta on the ROI columns only."""

    def __init__(self, base, n):
        super().__init__()
        self.base = base
        self.delta = torch.nn.Parameter(torch.zeros(len(ROI_IDX)))
        self.register_buffer("mask", torch.zeros(len(ROI_IDX), n))
        for j, c in enumerate(ROI_IDX):
            self.mask[j, c] = 1.0

    def forward(self, X):
        return self.base(torch.as_tensor(X, dtype=torch.float64) + self.delta @ self.mask)


def fit_source(name, X, y, seed):
    """Returns (model, score_fn, info). Torch models are returned in eval mode."""
    kind, opt, _ = MODELS[name]
    n = X["train"].shape[1]
    if kind == "logreg":
        sk, info = classical.fit_select("logreg", X["train"], y["train"], X["val"], y["val"], seed=seed)
        m = TorchLinear(sk)
        return m, (lambda Z: m(Z).detach().numpy()), info
    if kind == "mlp":
        best = (-np.inf, None)
        for lr in [0.01, 0.05]:
            m = R.TorchMLP(n, d=1, h=R.mlp_width_for(n, 1, 71), seed=seed)
            sc, info = R.train_torch(m, X["train"], y["train"], X["val"], y["val"], lr=lr, seed=seed)
            if info["val_auc"] > best[0]:
                best = (info["val_auc"], (m, sc, info | {"hparams": {"lr": lr}}))
        return best[1]
    if kind == "vqc":
        m = R.FlexVQC(n, 3, encoding=opt["encoding"], seed=seed)
        sc, info = R.train_torch(m, X["train"], y["train"], X["val"], y["val"], lr=0.05, seed=seed)
        return m, sc, info
    if kind == "rbf_svm":
        sk, info = classical.fit_select("rbf_svm", X["train"], y["train"], X["val"], y["val"], seed=seed)
        return sk, (lambda Z: sk.decision_function(Z)), info
    if kind == "qsvm":
        q, info = quantum.fit_qsvm(X["train"], y["train"], X["val"], y["val"], seed=seed, grid=QGRID, **opt)
        return q, (lambda Z: quantum.qsvm_score(q, Z)), info
    raise KeyError(kind)


# =============================================================== few-shot adaptation
def finetune(m, adapter, Xk, yk, steps=FT["steps"], lr=FT["lr"], l2sp=FT["l2sp"], seed=0):
    """Fine-tune the torch source model IN PLACE on (Xk, yk); returns (adapted model, restore()).
    (In place + restore instead of deepcopy, because the PennyLane QNode does not deep-copy cleanly.)"""
    torch.manual_seed(seed)
    state = {k: v.clone() for k, v in m.state_dict().items()}

    def restore():
        m.load_state_dict(state)
        for p in m.parameters():
            p.requires_grad_(True)
    n = Xk.shape[1]
    if adapter == "offset":
        model = Shifted(m, n)
        for p in m.parameters():
            p.requires_grad_(False)
        params = [model.delta]
    else:
        model = m
        for p in m.parameters():
            p.requires_grad_(adapter == "full")
        if adapter == "head":
            head = m.head if hasattr(m, "head") else m.out if hasattr(m, "out") else m.lin
            for p in head.parameters():
                p.requires_grad_(True)
        params = [p for p in model.parameters() if p.requires_grad]
    ref = [p.detach().clone() for p in params]
    opt = torch.optim.Adam(params, lr=lr)
    yt = torch.as_tensor(yk, dtype=torch.float64)
    pw = torch.tensor((yk == 0).sum() / max((yk == 1).sum(), 1), dtype=torch.float64)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    for _ in range(steps):
        loss = lossf(model(Xk), yt) + l2sp * sum(((p - r) ** 2).sum() for p, r in zip(params, ref))
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model, restore


def svm_augment(name, model, Xtr, ytr, Xk, yk):
    """Refit a kernel SVM with fixed hyperparameters on source train + k target subjects."""
    kind = MODELS[name][0]
    Xa, ya = np.vstack([Xtr, Xk]), np.concatenate([ytr, yk])
    w = np.concatenate([np.ones(len(ytr)), np.full(len(yk), W_TGT)])
    if kind == "rbf_svm":
        p = model.get_params()
        sk = SVC(kernel="rbf", class_weight="balanced", C=p["C"], gamma=p["gamma"]).fit(Xa, ya, sample_weight=w)
        return lambda Z: sk.decision_function(Z)
    g, reps, im = model["gamma"], model["reps"], model["input_map"]
    Sa = quantum.zz_states(Xa, g, reps, im)
    sk = SVC(kernel="precomputed", class_weight="balanced", C=model["svm"].C).fit(
        quantum.fidelity_kernel(Sa, Sa), ya, sample_weight=w)
    return lambda Z: sk.decision_function(quantum.fidelity_kernel(quantum.zz_states(Z, g, reps, im), Sa))


def kshot_draw(y_tgt, k, split, seed, draw):
    """Stratified k-subject draw from the target; same draw for every model (seeded by split/seed/k/draw)."""
    rng = np.random.default_rng([zlib.crc32(split.encode()), seed, k, draw])
    pos, neg = np.flatnonzero(y_tgt == 1), np.flatnonzero(y_tgt == 0)
    kp = min(max(1, int(round(k * len(pos) / len(y_tgt)))), k - 1)
    sel = np.concatenate([rng.choice(pos, kp, replace=False), rng.choice(neg, k - kp, replace=False)])
    rest = np.setdiff1d(np.arange(len(y_tgt)), sel)
    return sel, rest


# =============================================================== one job = (model, split, seed)
def run_job(name, split, seed, fold, ks=(4, 10, 20, 40), draws=5, m_unlab=(10, 25, 50, 100), m_draws=5,
            do_fewshot=True):
    torch.set_num_threads(1)
    kind, _, family = MODELS[name]
    X, y, ids, raw, pp = prepare(fold)
    t0 = time.time()
    model, score, info = fit_source(name, X, y, seed)
    base = dict(model=name, family=family, kind=kind, split=split, seed=seed, val_auc=info["val_auc"],
                n_params=info.get("n_params"), hparams=str(info.get("hparams", "")))
    auc_id = safe_auc(y["test_id"], score(X["test_id"]))
    rows, preds = [], {}
    yt, idt, rt = y["test_ood"], ids["test_ood"], raw["test_ood"]

    # ---- 1. test-time standardization, stats from all unlabeled target subjects
    for mode in TTS_MODES:
        s = score(target_transform(pp, rt, rt, mode))
        rows.append(base | dict(part="tts", variant=mode, m_unlab="all", draw=0,
                                auc_id=auc_id, auc_ood=safe_auc(yt, s)))
        preds[("tts", mode, "all", 0)] = (idt, yt, s)
    # ---- 1b. TTS with only m unlabeled target subjects
    for m in m_unlab:
        for d in range(m_draws):
            ref = np.random.default_rng([seed, m, d]).choice(len(rt), min(m, len(rt)), replace=False)
            s = score(target_transform(pp, rt, rt[ref], "tts"))
            rows.append(base | dict(part="tts_m", variant="tts", m_unlab=m, draw=d,
                                    auc_id=auc_id, auc_ood=safe_auc(yt, s)))

    # ---- 2. few-shot fine-tuning on k labeled target subjects (source scaler, as deployed)
    if do_fewshot:
        Xt = X["test_ood"]
        s_erm = score(Xt)
        adapters = ["augment"] if kind in ("rbf_svm", "qsvm") else \
                   ["full"] if kind == "logreg" else ["offset", "head", "full"]
        for k in ks:
            for d in range(draws):
                sel, rest = kshot_draw(yt, k, split, seed, d)
                ev = (idt[rest], yt[rest])
                rows.append(base | dict(part="fewshot", variant="none", k=k, draw=d, auc_id=auc_id,
                                        auc_ood=safe_auc(yt[rest], s_erm[rest])))
                preds[("fewshot", "none", k, d)] = (*ev, s_erm[rest])
                for a in adapters:
                    if a == "augment":
                        sc = svm_augment(name, model, X["train"], y["train"], Xt[sel], yt[sel])
                        a_id = safe_auc(y["test_id"], sc(X["test_id"]))
                    else:
                        mm, restore = finetune(model, a, Xt[sel], yt[sel], seed=d)
                        with torch.no_grad():
                            a_id = safe_auc(y["test_id"], mm(X["test_id"]).numpy())
                            s = mm(Xt[rest]).numpy()
                        restore()
                    if a == "augment":
                        s = sc(Xt[rest])
                    rows.append(base | dict(part="fewshot", variant=a, k=k, draw=d, auc_id=a_id,
                                            auc_ood=safe_auc(yt[rest], s)))
                    preds[("fewshot", a, k, d)] = (*ev, s)
                if name == "logreg":                     # target-only baseline, run once per draw
                    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(Xt[sel], yt[sel])
                    s = lr.decision_function(Xt[rest])
                    rows.append(base | dict(model="logreg target-only", part="fewshot", variant="target-only",
                                            k=k, draw=d, auc_id=np.nan, auc_ood=safe_auc(yt[rest], s)))
                    preds[("fewshot_tonly", "target-only", k, d)] = (*ev, s)
    for r in rows:
        r["gap"] = r["auc_id"] - r["auc_ood"]
        r["time"] = time.time() - t0
    return rows, preds


# =============================================================== fast paired bootstrap
def _boot_aucs(y, s, idx):
    """AUC of s on y for every bootstrap resample (rows of idx), vectorized via Mann-Whitney ranks."""
    from scipy.stats import rankdata
    yb, sb = y[idx], s[idx]                                   # (B, n)
    r = rankdata(sb, axis=1)
    npos = yb.sum(1)
    nneg = yb.shape[1] - npos
    auc = ((r * yb).sum(1) - npos * (npos + 1) / 2) / np.maximum(npos * nneg, 1)
    return np.where((npos > 0) & (nneg > 0), auc, np.nan)


def bootstrap_diff(predsA, predsB, role="test_ood", n_boot=1000, seed=0):
    """Same estimator as regimes.bootstrap_diff (CI of the mean over runs of AUC(A) - AUC(B), subjects
    resampled jointly for A and B within each run), vectorized."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    point, boots = [], []
    for pa, pb in zip(predsA, predsB):
        ida, ya, sa = pa[role]
        idb, _, sb = pb[role]
        assert np.array_equal(ida, idb)
        ya = np.asarray(ya)
        point.append(roc_auc_score(ya, sa) - roc_auc_score(ya, sb))
        idx = rng.integers(0, len(ya), (n_boot, len(ya)))
        boots.append(_boot_aucs(ya, np.asarray(sa), idx) - _boot_aucs(ya, np.asarray(sb), idx))
    res = np.nanmean(np.vstack(boots), 0)
    lo, hi = np.nanpercentile(res, [2.5, 97.5])
    return float(np.mean(point)), float(lo), float(hi)
