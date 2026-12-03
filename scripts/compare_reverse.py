"""Forward (1.5T->3T) vs reverse (3T->1.5T) summary tables -> results/tables/reverse_*.csv"""
import pickle
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]; RES, TAB = ROOT / "results", ROOT / "results" / "tables"
ld = lambda p: pickle.load(open(RES / p, "rb"))
abl = pd.read_csv(RES / "ablation_encoding_CN_AD.csv")
ren = {("vqc", "sym"): "VQC L=3 sym", ("vqc", "arctan"): "VQC L=3 arctan", ("qsvm", "r2-linear"): "QSVM r2-linear"}
fa = [ld("regimes_A_CN_AD.pkl")[0], ld("regimes_B_CN_AD.pkl")[0]]
for (m, v), nm in ren.items():
    fa.append(abl[(abl.model == m) & (abl.variant == v) & (abl.fold == 0)].assign(model=nm))
fwd = pd.concat(fa, ignore_index=True)
fwd = fwd[fwd.split.isin(["paired", "field_strength"])].assign(direction="1.5T→3T")
rev = ld("reverse_A_CN_AD.pkl")[0].assign(direction="3T→1.5T")
rev["split"] = rev.split.str.replace("_rev", "")
ORDER = ["logreg", "RBF-SVM", "MLP sklearn (73)", "VQC L=3 sym", "VQC L=3", "VQC L=3 arctan",
         "reup-full L=3", "reup-split L=3", "QSVM r2-linear", "QSVM fidelity r1-arctan"]
both = pd.concat([fwd, rev], ignore_index=True)
both = both[both.model.isin(ORDER)]
# validation-selected VQC encoding (sym/half/arctan), as in notebook 02
enc = both[both.model.isin(["VQC L=3 sym", "VQC L=3", "VQC L=3 arctan"])]
sel = enc.loc[enc.groupby(["direction", "split", "seed"]).val_auc.idxmax()].assign(model="VQC* (val-selected enc.)")
both = pd.concat([both, sel], ignore_index=True)
ORDER.append("VQC* (val-selected enc.)")
t = both.groupby(["split", "model", "direction"])[["val_auc", "auc_id", "auc_ood", "gap"]].mean().unstack("direction")
t = t.reindex(pd.MultiIndex.from_product([["paired", "field_strength"], ORDER])).round(3)
t.to_csv(TAB / "reverse_main_CN_AD.csv")
pd.set_option("display.width", 220, "display.max_columns", 20, "display.max_rows", 100)
print("=== Full training set: mean over 5 seeds"); print(t)
print("\nVQC* picks (reverse):", sel[sel.direction == "3T→1.5T"].groupby("split").apply(
    lambda d: enc.loc[d.index].model.value_counts().to_dict() if False else None).to_dict())
print(enc.loc[enc.groupby(["direction", "split", "seed"]).val_auc.idxmax()].groupby(["direction", "split"]).model.value_counts())

# paired-bootstrap CI for QSVM r1-arctan vs RBF-SVM and best-quantum vs logreg, per direction
def diff_ci(d, a, b, col="auc_ood", sp="field_strength"):
    x = d[(d.split == sp)].pivot_table(index="seed", columns="model", values=col)
    v = (x[a] - x[b]).values
    bs = [np.random.default_rng(i).choice(v, len(v)).mean() for i in range(2000)]
    return f"{v.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]"

# DG
dgf = pd.read_csv(RES / "dg_CN_AD.csv"); dgf = dgf[dgf.split.isin(["paired", "field_strength"]) & dgf.model.isin(["vqc", "rbf_svm"])]
dgf = dgf.assign(direction="1.5T→3T", encoding="sym")
dgr = ld("reverse_DG_CN_AD.pkl").assign(direction="3T→1.5T"); dgr["split"] = dgr.split.str.replace("_rev", "")
erm_r = both[(both.direction == "3T→1.5T") & both.model.isin(["VQC L=3 sym", "VQC L=3", "RBF-SVM", "logreg"])]
erm_r = erm_r.assign(model=erm_r.model.map({"VQC L=3 sym": "vqc", "VQC L=3": "vqc", "RBF-SVM": "rbf_svm", "logreg": "logreg"}),
                     encoding=erm_r.model.map({"VQC L=3": "half"}).fillna("sym"), dg="erm")
dg = pd.concat([dgf, dgr, erm_r], ignore_index=True)
td = dg.groupby(["split", "model", "encoding", "dg", "direction"])[["auc_id", "auc_ood", "gap"]].mean().unstack("direction").round(3)
td.to_csv(TAB / "reverse_dg_CN_AD.csv"); print("\n=== ComBat (forward VQC rows = sym encoding)"); print(td)

# small-N
cf = ld("regimes_C_CN_AD.pkl")[0].assign(direction="1.5T→3T")
cr = ld("reverse_C_CN_AD.pkl")[0].assign(direction="3T→1.5T"); cr["split"] = cr.split.str.replace("_rev", "")
SM = ["logreg", "RBF-SVM", "MLP sklearn (73)", "VQC L=3", "QSVM fidelity r1-arctan"]
c = pd.concat([cf, cr]); c = c[c.model.isin(SM) & c.split.isin(["paired", "field_strength"])]
tc = c.groupby(["direction", "split", "model", "N"]).auc_ood.mean().unstack("N").round(3)
tc.to_csv(TAB / "reverse_smalln_CN_AD.csv"); print("\n=== small-N AUC_OOD (10 reps)"); print(tc)
for d0 in ["1.5T→3T", "3T→1.5T"]:
    for sp in ["field_strength", "paired"]:
        x = c[(c.direction == d0) & (c.split == sp)]
        out = []
        for n in [20, 40, 80, 160]:
            p = x[x.N == n].pivot_table(index="rep", columns="model", values="auc_ood")
            v = (p["QSVM fidelity r1-arctan"] - p["RBF-SVM"]).values
            bs = [np.random.default_rng(i).choice(v, len(v)).mean() for i in range(2000)]
            out.append(f"N={n}: {v.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]")
        print(f"QSVM - RBF-SVM AUC_OOD  {d0} {sp}: " + "  ".join(out))
