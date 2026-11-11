"""Metrics, thresholds and bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve


def youden_threshold(y, s) -> float:
    fpr, tpr, thr = roc_curve(y, s)
    return float(thr[np.argmax(tpr - fpr)])


def safe_auc(y, s) -> float:
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def metrics(y, s, thr) -> dict:
    return {"auc": safe_auc(y, s),
            "bacc": float(balanced_accuracy_score(y, (s >= thr).astype(int)))}


def _boot_auc(y, s, idx):
    yb = y[idx]
    return roc_auc_score(yb, s[idx]) if 0 < yb.sum() < len(yb) else np.nan


def bootstrap_gap(y_id, s_id, y_ood, s_ood, n_boot=1000, seed=0, paired_ids=None):
    """95% CIs for AUC_ID, AUC_OOD and gap = AUC_ID - AUC_OOD.

    Independent resampling of the two test sets, or a paired bootstrap (same
    resampled subjects in both) when `paired_ids` = (ids_id, ids_ood) is given.
    """
    rng = np.random.default_rng(seed)
    y_id, s_id, y_ood, s_ood = map(np.asarray, (y_id, s_id, y_ood, s_ood))
    if paired_ids is not None:
        a, b = map(np.asarray, paired_ids)
        pos_b = {v: i for i, v in enumerate(b)}
        order = np.array([pos_b[v] for v in a])      # align OOD rows to ID rows
        y_ood, s_ood = y_ood[order], s_ood[order]
    res = np.full((n_boot, 3), np.nan)
    for i in range(n_boot):
        ia = rng.integers(0, len(y_id), len(y_id))
        ib = ia if paired_ids is not None else rng.integers(0, len(y_ood), len(y_ood))
        a_id, a_ood = _boot_auc(y_id, s_id, ia), _boot_auc(y_ood, s_ood, ib)
        res[i] = a_id, a_ood, a_id - a_ood
    lo, hi = np.nanpercentile(res, [2.5, 97.5], axis=0)
    return {f"{k}_lo": lo[j] for j, k in enumerate(["auc_id", "auc_ood", "gap"])} | \
           {f"{k}_hi": hi[j] for j, k in enumerate(["auc_id", "auc_ood", "gap"])}
