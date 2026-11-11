"""Data pipeline: load the UCSF FreeSurfer 7.x table, QC, join diagnosis and
demographics, build the per-scan feature table.

All domain labels (field strength, site, phase, FreeSurfer version) come from the
FreeSurfer table itself. Diagnosis comes from DXSUM and age/sex from PTDEMOG,
both downloaded from ADNI/LONI IDA and placed in Data/.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

# Bilateral regions from the synopsis: (name, left code, right code)
REGIONS = [
    ("hippocampus", "ST29SV", "ST88SV"),
    ("entorhinal", "ST24CV", "ST83CV"),
    ("lat_ventricle", "ST37SV", "ST96SV"),
    ("fusiform", "ST26CV", "ST85CV"),
    ("mid_temporal", "ST40CV", "ST99CV"),
]
ICV = "ST10CV"
ICV_RANGE = (0.9e6, 2.2e6)   # mm^3
FEATURES = [r[0] for r in REGIONS] + ["age", "sex"]

DX_MAP = {1: "CN", 2: "MCI", 3: "AD"}
# DXCHANGE (ADNI-GO/2) -> current diagnosis, as in the ADNI pooled mapping
DXCHANGE_MAP = {1: 1, 7: 1, 9: 1, 2: 2, 4: 2, 8: 2, 3: 3, 5: 3, 6: 3}


def _find(data_dir: str, pattern: str) -> str | None:
    hits = sorted(glob.glob(os.path.join(data_dir, pattern)))
    return hits[-1] if hits else None


def load_freesurfer(data_dir: str) -> pd.DataFrame:
    path = _find(data_dir, "UCSFFSX7_*[0-9].csv")
    fs = pd.read_csv(path, low_memory=False)
    fs["EXAMDATE"] = pd.to_datetime(fs["EXAMDATE"], errors="coerce")
    fs["SITE"] = fs["PTID"].str.split("_").str[0]
    fs["FS"] = fs["FIELD_STRENGTH"].map({"1.5T": 1.5, "3T": 3.0})
    return fs


def apply_qc(fs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop scans failing UCSF QC; drop exact duplicate scans of one visit/field."""
    n0 = len(fs)
    fail = (fs["OVERALLQC"] == "Fail") | (fs["HIPPOQC"] == "Fail")
    fs = fs[~fail].copy()
    n_fail = n0 - len(fs)
    need = [c for r in REGIONS for c in r[1:]] + [ICV]
    miss = fs[need].isna().any(axis=1)
    fs = fs[~miss]
    n_miss = int(miss.sum())
    # ICV failures: some scans (mostly 3T, QC not rated) report ICV ~2.8 L while regional
    # volumes are normal, which halves every ICV-normalised feature. Plausible adult ICV: 0.9-2.2 L.
    bad_icv = ~fs[ICV].between(ICV_RANGE[0], ICV_RANGE[1])
    fs = fs[~bad_icv]
    n_icv = int(bad_icv.sum())
    # one scan per (RID, VISCODE2, field strength): prefer QC Pass, latest image
    fs = fs.assign(_qcrank=(fs["OVERALLQC"] == "Pass").astype(int))
    fs = (fs.sort_values(["_qcrank", "IMAGEUID"], ascending=False)
            .drop_duplicates(["RID", "VISCODE2", "FIELD_STRENGTH"])
            .drop(columns="_qcrank"))
    log = dict(raw=n0, qc_fail=int(n_fail), missing_roi=n_miss, implausible_icv=n_icv,
               duplicates=n0 - n_fail - n_miss - n_icv - len(fs), kept=len(fs))
    return fs.reset_index(drop=True), log


def find_pairs(fs: pd.DataFrame) -> pd.DataFrame:
    """Visits with both a 1.5T and a 3T scan (same RID, same VISCODE2)."""
    g = fs.groupby(["RID", "VISCODE2"])["FIELD_STRENGTH"].nunique()
    pairs = g[g == 2].reset_index()[["RID", "VISCODE2"]]
    return pairs


# ---------------------------------------------------------------- labels
def load_dxsum(data_dir: str) -> pd.DataFrame:
    path = _find(data_dir, "DXSUM*.csv")
    if path is None:
        raise FileNotFoundError(
            "No DXSUM*.csv in Data/. Download 'Diagnostic Summary [ADNI1,GO,2,3,4]' "
            "from LONI IDA (Study Data > Assessments > Diagnosis).")
    dx = pd.read_csv(path, low_memory=False)
    d = pd.Series(np.nan, index=dx.index)
    if "DIAGNOSIS" in dx:
        d = pd.to_numeric(dx["DIAGNOSIS"], errors="coerce")
    if "DXCURREN" in dx:
        d = d.fillna(pd.to_numeric(dx["DXCURREN"], errors="coerce"))
    if "DXCHANGE" in dx:
        d = d.fillna(pd.to_numeric(dx["DXCHANGE"], errors="coerce").map(DXCHANGE_MAP))
    dx["DX"] = d.map(DX_MAP)
    vc = "VISCODE2" if "VISCODE2" in dx else "VISCODE"
    dx["DXDATE"] = pd.to_datetime(dx.get("EXAMDATE"), errors="coerce")
    dx = dx.rename(columns={vc: "VISCODE2"})
    return dx.loc[dx["DX"].notna(), ["RID", "VISCODE2", "DXDATE", "DX"]]


def load_demog(data_dir: str) -> pd.DataFrame:
    path = _find(data_dir, "PTDEMOG*.csv")
    if path is None:
        raise FileNotFoundError(
            "No PTDEMOG*.csv in Data/. Download 'Subject Demographics [ADNI1,GO,2,3,4]' "
            "from LONI IDA (Study Data > Subject Characteristics > Demographics).")
    dm = pd.read_csv(path, low_memory=False)
    out = pd.DataFrame({"RID": dm["RID"]})
    out["SEX"] = pd.to_numeric(dm["PTGENDER"], errors="coerce").map({1: "M", 2: "F"})
    # Pooled view: PTDOB = "MM/YYYY"; PTDOBYY may be a year or a date string ("1931-01-01")
    yy = pd.Series(np.nan, index=dm.index)
    mm = pd.Series(np.nan, index=dm.index)
    if "PTDOB" in dm:
        parts = dm["PTDOB"].astype(str).str.extract(r"^(?:(\d{1,2})/)?(\d{4})$")
        mm, yy = pd.to_numeric(parts[0], errors="coerce"), pd.to_numeric(parts[1], errors="coerce")
    if "PTDOBYY" in dm:
        y2 = dm["PTDOBYY"].astype(str).str.extract(r"(\d{4})")[0]
        yy = yy.fillna(pd.to_numeric(y2, errors="coerce"))
    if "PTDOBMM" in dm:
        mm = mm.fillna(pd.to_numeric(dm["PTDOBMM"], errors="coerce"))
    mm = mm.where(mm.between(1, 12)).fillna(7)      # unknown month -> mid-year
    out["DOB"] = pd.to_datetime(pd.DataFrame(dict(year=yy, month=mm, day=1)), errors="coerce")
    out = out[(out["SEX"].notna()) | (out["DOB"].notna())]
    # one row per subject: first non-null value of each field
    return out.groupby("RID").agg({"SEX": "first", "DOB": "first"}).reset_index()


def join_labels(fs: pd.DataFrame, dx: pd.DataFrame, dm: pd.DataFrame,
                max_days: int = 180) -> pd.DataFrame:
    """Diagnosis by RID+VISCODE2 (sc/scmri fall back to bl), else nearest DX
    visit within max_days. Age/sex from demographics."""
    dx1 = dx.drop_duplicates(["RID", "VISCODE2"])
    key = fs[["RID", "VISCODE2", "EXAMDATE"]].copy()
    key["_row"] = np.arange(len(fs))
    m = key.merge(dx1[["RID", "VISCODE2", "DX"]], on=["RID", "VISCODE2"], how="left")
    alt = key.assign(VISCODE2=key["VISCODE2"].replace({"sc": "bl", "scmri": "bl"}))
    m2 = alt.merge(dx1[["RID", "VISCODE2", "DX"]], on=["RID", "VISCODE2"], how="left")
    dxv = m.set_index("_row")["DX"].fillna(m2.set_index("_row")["DX"])
    # nearest date fallback
    todo = dxv[dxv.isna()].index
    if len(todo):
        k = key.loc[todo].dropna(subset=["EXAMDATE"]).sort_values("EXAMDATE")
        d = dx.dropna(subset=["DXDATE"]).sort_values("DXDATE")
        near = pd.merge_asof(k, d[["RID", "DXDATE", "DX"]], left_on="EXAMDATE",
                             right_on="DXDATE", by="RID", direction="nearest",
                             tolerance=pd.Timedelta(days=max_days))
        dxv.loc[near["_row"].values] = near["DX"].values
    out = fs.copy()
    out["DX"] = dxv.sort_index().values
    out["DX_SOURCE"] = np.where(m["DX"].notna().values, "exact",
                                np.where(out["DX"].notna(), "fallback", "none"))
    out = out.merge(dm, on="RID", how="left")
    out["AGE"] = (out["EXAMDATE"] - out["DOB"]).dt.days / 365.25
    return out


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Bilateral volumes normalised by ICV (x1000 for readable scale), age, sex."""
    df = df.copy()
    for name, l, r in REGIONS:
        df[name] = (df[l] + df[r]) / df[ICV] * 1e3
    df["age"] = df["AGE"]
    df["sex"] = (df["SEX"] == "F").astype(float).where(df["SEX"].notna())
    return df


def build_scan_table(data_dir: str) -> tuple[pd.DataFrame, dict]:
    fs, log = apply_qc(load_freesurfer(data_dir))
    dx, dm = load_dxsum(data_dir), load_demog(data_dir)
    df = add_features(join_labels(fs, dx, dm))
    log["with_dx"] = int(df["DX"].notna().sum())
    return df, log
