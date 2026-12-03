"""Reverse-direction domain splits: source = 3T, target = 1.5T.

  field_strength_rev : train/val/ID-test = baseline 3T scans, OOD = baseline 1.5T scans
  paired_rev         : train/val = baseline 3T subjects without a paired visit;
                       test_id = paired subjects' 3T scan, test_ood = their 1.5T scan
Same cohort, task, seeds and fractions as splits.make_folds (forward direction).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qad import data, splits
from qad.splits import label, baseline_scans, _split_source, _rows


def load():
    scans, _ = data.build_scan_table(ROOT / "Data")
    fs, _ = data.apply_qc(data.load_freesurfer(ROOT / "Data"))
    return scans, data.find_pairs(fs)


def make_reverse_folds(scans, pairs, task="CN_AD", seeds=range(5), id_frac=0.2, val_frac=0.2):
    lab = label(scans, task)
    usable = scans[scans["DX"].notna() & scans["age"].notna() & scans["sex"].notna()]
    base = lab[lab["IMAGEUID"].isin(baseline_scans(usable)["IMAGEUID"])]
    out = []
    src, tgt = base[base["FS"] == 3.0], base[base["FS"] == 1.5]
    for s in seeds:
        tr, va, te = _split_source(src, s, id_frac, val_frac)
        out += [_rows(src, tr, "field_strength_rev", 0, s, "train"),
                _rows(src, va, "field_strength_rev", 0, s, "val"),
                _rows(src, te, "field_strength_rev", 0, s, "test_id"),
                _rows(tgt, tgt.index, "field_strength_rev", 0, s, "test_ood")]
    # paired test sets: identical construction to the forward split
    pr = pairs.merge(lab[["RID", "VISCODE2", "EXAMDATE"]].drop_duplicates(["RID", "VISCODE2"]),
                     on=["RID", "VISCODE2"])
    pr = pr.sort_values("EXAMDATE").drop_duplicates("RID")
    pv = lab.merge(pr[["RID", "VISCODE2"]], on=["RID", "VISCODE2"])
    p15, p3 = pv[pv["FS"] == 1.5], pv[pv["FS"] == 3.0]
    keep = np.intersect1d(p15["RID"], p3["RID"])
    p15 = lab.loc[lab["IMAGEUID"].isin(p15[p15.RID.isin(keep)]["IMAGEUID"])]
    p3 = lab.loc[lab["IMAGEUID"].isin(p3[p3.RID.isin(keep)]["IMAGEUID"])]
    pool = base[(base["FS"] == 3.0) & ~base["RID"].isin(pairs["RID"])]
    for s in seeds:
        tr, va, _ = _split_source(pool, s, id_frac, val_frac, with_id=False)
        out += [_rows(pool, tr, "paired_rev", 0, s, "train"),
                _rows(pool, va, "paired_rev", 0, s, "val"),
                _rows(p3, p3.index, "paired_rev", 0, s, "test_id"),
                _rows(p15, p15.index, "paired_rev", 0, s, "test_ood")]
    folds = pd.concat(out, ignore_index=True)
    folds["task"] = task
    return folds


if __name__ == "__main__":
    scans, pairs = load()
    # sanity: the forward builder on this data reproduces the saved forward folds
    fwd, _ = splits.make_folds(scans, pairs, "CN_AD", seeds=range(5), n_site_groups=5)
    saved = pd.read_csv(ROOT / "folds" / "folds_CN_AD.csv")
    k = ["split", "fold", "seed", "scan_id", "RID", "role"]
    a = fwd[k].sort_values(k).reset_index(drop=True); b = saved[k].sort_values(k).reset_index(drop=True)
    assert a.astype(str).equals(b.astype(str)), "forward folds do not reproduce"
    print("forward folds reproduce saved folds_CN_AD.csv")
    rev = make_reverse_folds(scans, pairs)
    leak = splits.check_folds(rev.assign(split=rev.split.str.replace("paired_rev", "paired")))
    assert leak[["train_val", "train_test", "val_test", "id_ood"]].values.sum() == 0
    print("leakage check passed")
    rev.to_csv(ROOT / "folds" / "folds_rev_CN_AD.csv", index=False)
    lab = splits.label(scans, "CN_AD").set_index("IMAGEUID")
    for sp in ["field_strength_rev", "paired_rev"]:
        f = rev[(rev.split == sp) & (rev.seed == 0)]
        print(sp, {r: (len(g), int(lab.loc[g.scan_id, "y"].sum())) for r, g in f.groupby("role")}, "(n, n_AD)")
    f = fwd[fwd.seed == 0]
    for sp in ["field_strength", "paired"]:
        g0 = f[f.split == sp]
        print("forward", sp, {r: (len(g), int(lab.loc[g.scan_id, "y"].sum())) for r, g in g0.groupby("role")})
