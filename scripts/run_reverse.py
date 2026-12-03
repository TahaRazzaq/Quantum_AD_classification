"""Run the main models on the reverse (3T -> 1.5T) splits. Same model specs as notebooks
02/03, so the forward numbers in results/regimes_*.pkl and all_runs/ablation CSVs are the
comparison. Output: results/reverse_{A,C,DG}_CN_AD.pkl (cached; QAD_RERUN=1 to redo)."""
import os, sys, time, pickle, warnings
from pathlib import Path
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
os.environ["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
from qad import data, runner, regimes as R
from qad.splits import get_fold

TASK, OUT = "CN_AD", ROOT / "results"
SEEDS, SPLITS = [0, 1, 2, 3, 4], ["paired_rev", "field_strength_rev"]
N_JOBS = max(1, (os.cpu_count() or 2) - 1)
QGRID = {"gamma": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], "C": [0.1, 1, 10]}

scans, _ = data.build_scan_table(ROOT / "Data")
folds = pd.read_csv(ROOT / "folds" / f"folds_rev_{TASK}.csv")
PREP = {}
for sp in SPLITS:
    for s in SEEDS:
        f = get_fold(folds, scans, sp, 0, s, TASK)
        X, y = runner.prepare(f)
        PREP[(sp, s)] = (X, y, {k: f[k]["RID"].values for k in f})

SPEC = {  # name -> (spec, family); names match notebook 03 where the model exists there
    "logreg": (dict(kind="logreg"), "Classical"),
    "RBF-SVM": (dict(kind="rbf_svm"), "Classical"),
    "MLP sklearn (73)": (dict(kind="mlp"), "Classical"),
    "VQC L=3": (dict(kind="vqc", L=3), "Quantum"),                      # half encoding
    "VQC L=3 sym": (dict(kind="vqc", L=3, encoding="sym"), "Quantum"),
    "VQC L=3 arctan": (dict(kind="vqc", L=3, encoding="arctan"), "Quantum"),
    "reup-full L=3": (dict(kind="vqc", L=3, upload="full"), "Quantum"),
    "reup-split L=3": (dict(kind="vqc", L=3, upload="split"), "Quantum"),
    "QSVM fidelity r1-arctan": (dict(kind="qsvm", reps=1, input_map="arctan", grid=QGRID), "Quantum"),
    "QSVM r2-linear": (dict(kind="qsvm", reps=2, input_map="linear", grid=QGRID), "Quantum"),
}
SMALL = ["logreg", "RBF-SVM", "MLP sklearn (73)", "VQC L=3", "QSVM fidelity r1-arctan"]


def run_jobs(jobs, tag):
    path = OUT / f"reverse_{tag}_{TASK}.pkl"
    if path.exists() and not os.environ.get("QAD_RERUN"):
        print(f"{tag}: cached"); return pickle.load(open(path, "rb"))
    jobs = sorted(jobs, key=lambda j: j[1]["kind"] != "vqc")
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS, backend="multiprocessing", max_nbytes=None, verbose=5)(
        delayed(R.run)(nm, sp, fam, split, seed, *PREP[(split, seed)], n_train=n, rep=rep)
        for nm, sp, fam, split, seed, n, rep in jobs)
    rows, preds = [], {}
    for (nm, sp, fam, split, seed, n, rep), (row, p) in zip(jobs, res):
        row.update(part=tag, N=n or "full"); rows.append(row)
        preds[(nm, split, row["rep"], row["N"])] = p
    out = (pd.DataFrame(rows), preds)
    pickle.dump(out, open(path, "wb"))
    print(f"{tag}: {len(jobs)} runs in {time.time() - t0:.0f}s", flush=True)
    return out


def dg_job(split, seed, model, enc):
    cfg = dict(n_layers=3, epochs=60, lr=0.05, batch=64, patience=12, encoding=enc)
    row, _, _ = runner.run_one(scans, folds, split, 0, seed, model, TASK, "combat", cfg, n_boot=0)
    return row


if __name__ == "__main__":
    A = run_jobs([(nm, *SPEC[nm], sp, s, None, s) for nm in SPEC for sp in SPLITS for s in SEEDS], "A")
    path = OUT / f"reverse_DG_{TASK}.pkl"
    if not path.exists() or os.environ.get("QAD_RERUN"):
        t0 = time.time()
        todo = [(sp, s, m, e) for sp in SPLITS for s in SEEDS
                for m, e in [("vqc", "sym"), ("vqc", "half"), ("rbf_svm", "sym"), ("logreg", "sym")]]
        rows = Parallel(n_jobs=N_JOBS, backend="multiprocessing", verbose=5)(delayed(dg_job)(*j) for j in todo)
        dg = pd.DataFrame(rows).assign(encoding=[j[3] for j in todo])
        pickle.dump(dg, open(path, "wb")); print(f"DG: {len(todo)} runs in {time.time()-t0:.0f}s", flush=True)
    C = run_jobs([(nm, *SPEC[nm], sp, SEEDS[r % 5], n, r) for nm in SMALL for sp in SPLITS
                  for n in [20, 40, 80, 160] for r in range(10)], "C")
    print("done")
