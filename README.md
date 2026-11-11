# Quantum domain generalisation for Alzheimer's classification (ADNI)

Do quantum classifiers (VQC, data re-uploading VQC, quantum-kernel SVM) lose less AUC than
parameter-matched classical models when tested on unseen scanners/sites? See
`24030023_24280004_QML_project_synopsis.pdf` for the pre-registered hypotheses.

## Layout
```
Data/                      ADNI tables (not redistributable; keep this repo private)
src/qad/                   data.py, splits.py, preprocess.py, classical.py, quantum.py,
                           combat.py, evaluation.py, runner.py
notebooks/01_first_pass.ipynb   deliverable 1: pipeline, folds, baselines, first quantum runs
folds/                     fixed folds (written by the notebook)
results/                   per-run CSVs, summary tables, figures
report/deliverable1.tex    introduction + methods
```

## Data needed in `Data/`
* `UCSFFSX7_*.csv` – UCSF cross-sectional FreeSurfer 7.x (included)
* `DXSUM*.csv` – Diagnostic Summary [ADNI1,GO,2,3,4] (LONI IDA → Study Data → Assessments → Diagnosis)
* `PTDEMOG*.csv` – Subject Demographics [ADNI1,GO,2,3,4] (Study Data → Subject Characteristics → Demographics)

## Run
```bash
python -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m jupyter lab notebooks/01_first_pass.ipynb      # or:
cd notebooks && ../.venv/bin/python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 01_first_pass.ipynb
```
Flags at the top of the notebook: `QUANTUM_SEEDS`, `RUN_SECTION6`, `RUN_DG`, `RUN_NOISE`.

## Splits
| split | train | ID test | OOD test |
|---|---|---|---|
| field_strength | 1.5T first scans | 20% held-out 1.5T | 3T first scans |
| paired | ADNI-1 1.5T, non-paired subjects | paired subjects' 1.5T scan | same subjects' 3T scan, same visit |
| leave_sites_out (5 folds) | 4 site groups | 20% held-out of those | unseen site group |
