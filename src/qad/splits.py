"""Fixed domain splits. Every split is written to a long table with one row per
(split, fold, seed, scan) and a role in {train, val, test_id, test_ood}, so all
models read exactly the same subjects.

Splits (synopsis Table I):
  field_strength : source = baseline 1.5T scans, target = baseline 3T scans
  paired         : train = ADNI-1 1.5T subjects without a paired visit;
                   test_id = paired subjects' 1.5T scan, test_ood = their 3T scan
                   (same subject, same visit)
  leave_sites_out: 5 fixed site groups; source = 4 groups, target = 1 group
In every split the in-domain test set is a stratified 20% of the source subjects
(for `paired` it is the paired 1.5T scans), and validation is 20% of the rest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TASKS = {
    "CN_AD": {"CN": 0, "AD": 1},
    "CN_IMP": {"CN": 0, "MCI": 1, "AD": 1},   # fallback: CN vs impaired
}


def label(df: pd.DataFrame, task: str) -> pd.DataFrame:
    m = TASKS[task]
    df = df[df["DX"].isin(m) & df["age"].notna() & df["sex"].notna()].copy()
    df["y"] = df["DX"].map(m).astype(int)
    return df


def baseline_scans(df: pd.DataFrame) -> pd.DataFrame:
    """One scan per subject: the earliest usable scan (no leakage across visits)."""
    return (df.sort_values(["RID", "EXAMDATE", "FS"])
              .drop_duplicates("RID", keep="first"))


def site_groups(df: pd.DataFrame, n_groups: int = 5) -> dict:
    """Greedy, label-free: assign sites (largest first) to the smallest group."""
    counts = df.groupby("SITE")["RID"].nunique().sort_values(ascending=False)
    load = np.zeros(n_groups)
    groups = {}
    for site, c in counts.items():
        g = int(np.argmin(load))
        groups[site] = g
        load[g] += c
    return groups


def _split_source(src: pd.DataFrame, seed: int, id_frac: float, val_frac: float,
                  with_id: bool = True):
    idx = src.index.values
    y = src["y"].values
    if with_id:
        tr_idx, id_idx = train_test_split(idx, test_size=id_frac, stratify=y,
                                          random_state=seed)
    else:
        tr_idx, id_idx = idx, np.array([], dtype=idx.dtype)
    tr_idx, va_idx = train_test_split(tr_idx, test_size=val_frac,
                                      stratify=src.loc[tr_idx, "y"].values,
                                      random_state=seed)
    return tr_idx, va_idx, id_idx


def _rows(df, idx, split, fold, seed, role):
    return pd.DataFrame({"split": split, "fold": fold, "seed": seed,
                         "scan_id": df.loc[idx, "IMAGEUID"].values,
                         "RID": df.loc[idx, "RID"].values, "role": role})


def make_folds(scans: pd.DataFrame, pairs: pd.DataFrame, task: str = "CN_AD",
               seeds=range(5), n_site_groups: int = 5, id_frac: float = 0.2,
               val_frac: float = 0.2) -> tuple[pd.DataFrame, dict]:
    lab = label(scans, task)
    # earliest usable (diagnosed, age/sex known) scan per subject, THEN keep task classes,
    # so MCI-at-baseline converters do not enter with a later AD scan
    usable = scans[scans["DX"].notna() & scans["age"].notna() & scans["sex"].notna()]
    first_ids = baseline_scans(usable)["IMAGEUID"]
    base = lab[lab["IMAGEUID"].isin(first_ids)]
    out, meta = [], {}

    # --- field strength: 1.5T -> 3T
    src, tgt = base[base["FS"] == 1.5], base[base["FS"] == 3.0]
    for s in seeds:
        tr, va, te = _split_source(src, s, id_frac, val_frac)
        out += [_rows(src, tr, "field_strength", 0, s, "train"),
                _rows(src, va, "field_strength", 0, s, "val"),
                _rows(src, te, "field_strength", 0, s, "test_id"),
                _rows(tgt, tgt.index, "field_strength", 0, s, "test_ood")]

    # --- paired 1.5T/3T, same subject and visit
    pr = pairs.merge(lab[["RID", "VISCODE2", "EXAMDATE"]].drop_duplicates(["RID", "VISCODE2"]),
                     on=["RID", "VISCODE2"])
    pr = pr.sort_values("EXAMDATE").drop_duplicates("RID")      # earliest paired visit
    pv = lab.merge(pr[["RID", "VISCODE2"]], on=["RID", "VISCODE2"])
    p15, p3 = pv[pv["FS"] == 1.5], pv[pv["FS"] == 3.0]
    keep = np.intersect1d(p15["RID"], p3["RID"])
    p15 = lab.loc[lab["IMAGEUID"].isin(p15[p15.RID.isin(keep)]["IMAGEUID"])]
    p3 = lab.loc[lab["IMAGEUID"].isin(p3[p3.RID.isin(keep)]["IMAGEUID"])]
    pool = base[(base["PHASE"] == "ADNI1") & (base["FS"] == 1.5) & ~base["RID"].isin(pairs["RID"])]
    for s in seeds:
        tr, va, _ = _split_source(pool, s, id_frac, val_frac, with_id=False)
        out += [_rows(pool, tr, "paired", 0, s, "train"),
                _rows(pool, va, "paired", 0, s, "val"),
                _rows(p15, p15.index, "paired", 0, s, "test_id"),
                _rows(p3, p3.index, "paired", 0, s, "test_ood")]
    meta["paired_subjects"] = int(len(keep))

    # --- leave-sites-out
    groups = site_groups(base, n_site_groups)
    g = base["SITE"].map(groups)
    for k in range(n_site_groups):
        src, tgt = base[g != k], base[g == k]
        for s in seeds:
            tr, va, te = _split_source(src, s, id_frac, val_frac)
            out += [_rows(src, tr, "leave_sites_out", k, s, "train"),
                    _rows(src, va, "leave_sites_out", k, s, "val"),
                    _rows(src, te, "leave_sites_out", k, s, "test_id"),
                    _rows(tgt, tgt.index, "leave_sites_out", k, s, "test_ood")]
    meta["site_groups"] = groups
    folds = pd.concat(out, ignore_index=True)
    folds["task"] = task
    return folds, meta


def get_fold(folds: pd.DataFrame, scans: pd.DataFrame, split: str, fold: int,
             seed: int, task: str) -> dict:
    f = folds[(folds.split == split) & (folds.fold == fold) & (folds.seed == seed)]
    lab = label(scans, task).set_index("IMAGEUID")
    return {r: lab.loc[f.loc[f.role == r, "scan_id"].values].reset_index()
            for r in ["train", "val", "test_id", "test_ood"]}


def check_folds(folds: pd.DataFrame) -> pd.DataFrame:
    """Leakage checks: no subject in two roles of the same (split, fold, seed),
    except `paired`, where test_id/test_ood are by design the same subjects."""
    rows = []
    for (sp, k, s), f in folds.groupby(["split", "fold", "seed"]):
        r = {role: set(f.loc[f.role == role, "RID"]) for role in
             ["train", "val", "test_id", "test_ood"]}
        tests = r["test_id"] | r["test_ood"]
        rows.append(dict(split=sp, fold=k, seed=s,
                         train_val=len(r["train"] & r["val"]),
                         train_test=len(r["train"] & tests),
                         val_test=len(r["val"] & tests),
                         id_ood=len(r["test_id"] & r["test_ood"]) if sp != "paired" else 0))
    return pd.DataFrame(rows)
