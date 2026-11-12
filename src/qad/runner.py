"""One experiment = (split, fold, seed, model, DG strategy). Every model sees the
same fold and the same preprocessed features."""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from . import classical, quantum
from .combat import ComBat
from .data import FEATURES, REGIONS
from .evaluation import bootstrap_gap, metrics, youden_threshold
from .preprocess import Preprocessor
from .splits import get_fold

ROI = [r[0] for r in REGIONS]
CLASSICAL = ["majority", "logreg", "rbf_svm", "mlp"]
QUANTUM = ["vqc", "vqc_reup", "qsvm"]


def prepare(fold: dict, dg: str = "erm", n_components=None):
    tr = fold["train"]
    parts = {k: v.copy() for k, v in fold.items()}
    if dg == "combat":
        # batch = scanner = site x field strength, so a 3T scan never gets its site's 1.5T correction
        batch = lambda d: (d["SITE"] + "_" + d["FIELD_STRENGTH"]).values
        cb = ComBat().fit(tr[ROI].values, batch(tr), tr[["age", "sex"]].values)
        for k, v in parts.items():
            v[ROI] = cb.transform(v[ROI].values, batch(v), v[["age", "sex"]].values)
    pp = Preprocessor(n_components).fit(parts["train"][FEATURES].values)
    X = {k: pp.transform(v[FEATURES].values) for k, v in parts.items()}
    y = {k: v["y"].values for k, v in parts.items()}
    return X, y


def run_one(scans, folds, split, fold, seed, model, task="CN_AD", dg="erm",
            cfg=None, n_boot=1000):
    cfg = cfg or {}
    f = get_fold(folds, scans, split, fold, seed, task)
    X, y = prepare(f, "combat" if dg == "combat" else "erm", cfg.get("n_components"))
    n_in = X["train"].shape[1]
    L = cfg.get("n_layers", 3)
    extra = {}
    if model in CLASSICAL:
        hidden = classical.mlp_hidden_for(n_in, quantum.vqc_params(n_in, L)) if model == "mlp" else None
        m, info = classical.fit_select(model, X["train"], y["train"], X["val"], y["val"],
                                       seed=seed, hidden=hidden)
        score = lambda Z: classical.score(m, Z)
        info["circuit_evals"] = 0
    elif model in ("vqc", "vqc_reup"):
        dom = None
        if dg == "coral":
            dom = pd.factorize(f["train"]["SITE"].map(lambda s: zlib.crc32(s.encode()) % cfg.get("coral_groups", 3)))[0]
        m, info = quantum.train_vqc(
            X["train"], y["train"], X["val"], y["val"], n_layers=L, reupload=(model == "vqc_reup"),
            seed=seed, epochs=cfg.get("epochs", 60), lr=cfg.get("lr", 0.05),
            batch=cfg.get("batch", 64), patience=cfg.get("patience", 12),
            coral_lambda=cfg.get("coral_lambda", 1.0) if dg == "coral" else 0.0, dom_tr=dom,
            encoding=cfg.get("encoding", "sym"))
        info["hparams"] = {"n_layers": L, "lr": cfg.get("lr", 0.05), "encoding": cfg.get("encoding", "sym")}
        extra["val_hist"] = info.pop("val_hist")
        score = lambda Z: quantum.vqc_score(m, Z)
        if cfg.get("noise"):
            extra["noisy_model"] = m
    elif model == "qsvm":
        m, info = quantum.fit_qsvm(X["train"], y["train"], X["val"], y["val"],
                                   max_train=cfg.get("qsvm_max_train"), seed=seed,
                                   reps=cfg.get("qsvm_reps", 2), input_map=cfg.get("qsvm_map", "linear"),
                                   grid=cfg.get("qsvm_grid", quantum.QSVM_GRID))
        score = lambda Z: quantum.qsvm_score(m, Z)
    else:
        raise KeyError(model)

    s = {k: score(X[k]) for k in ["val", "test_id", "test_ood"]}
    thr = youden_threshold(y["val"], s["val"])
    mid, mood = metrics(y["test_id"], s["test_id"], thr), metrics(y["test_ood"], s["test_ood"], thr)
    paired = (f["test_id"]["RID"].values, f["test_ood"]["RID"].values) if split == "paired" else None
    ci = bootstrap_gap(y["test_id"], s["test_id"], y["test_ood"], s["test_ood"],
                       n_boot=n_boot, seed=seed, paired_ids=paired) if n_boot else {}
    row = dict(task=task, split=split, fold=fold, seed=seed, model=model, dg=dg,
               n_in=n_in, n_train=len(y["train"]), n_id=len(y["test_id"]), n_ood=len(y["test_ood"]),
               val_auc=info["val_auc"], auc_id=mid["auc"], auc_ood=mood["auc"],
               gap=mid["auc"] - mood["auc"], bacc_id=mid["bacc"], bacc_ood=mood["bacc"],
               n_params=info["n_params"], train_time=info["train_time"],
               circuit_evals=info.get("circuit_evals", 0), hparams=str(info.get("hparams")), **ci)
    if model in ("vqc", "vqc_reup") and cfg.get("noise"):
        for name, nz in cfg["noise"].items():
            sid = quantum.vqc_score(m, X["test_id"], noise=nz, shots=cfg.get("shots"))
            sood = quantum.vqc_score(m, X["test_ood"], noise=nz, shots=cfg.get("shots"))
            a, b = metrics(y["test_id"], sid, thr)["auc"], metrics(y["test_ood"], sood, thr)["auc"]
            row[f"auc_id_{name}"], row[f"auc_ood_{name}"], row[f"gap_{name}"] = a, b, a - b
    preds = pd.concat([pd.DataFrame({"role": k, "RID": f[k]["RID"].values, "y": y[k], "score": s[k]})
                       for k in s]).assign(split=split, fold=fold, seed=seed, model=model, dg=dg)
    return row, preds, extra


def run_grid(scans, folds, models, splits=None, seeds=None, task="CN_AD", dg="erm",
             cfg=None, n_boot=1000, log=print):
    rows, preds = [], []
    keys = folds[["split", "fold", "seed"]].drop_duplicates()
    if splits:
        keys = keys[keys.split.isin(splits)]
    if seeds is not None:
        keys = keys[keys.seed.isin(seeds)]
    for model in models:
        for _, k in keys.iterrows():
            r, p, _ = run_one(scans, folds, k.split, int(k.fold), int(k.seed), model,
                              task, dg, cfg, n_boot)
            rows.append(r)
            preds.append(p)
            log(f"{model:9s} {dg:6s} {k.split:16s} f{k.fold} s{k.seed}  "
                f"AUC id={r['auc_id']:.3f} ood={r['auc_ood']:.3f} gap={r['gap']:+.3f}  "
                f"({r['train_time']:.1f}s)")
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)
