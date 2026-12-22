# M20 • Molecular graph convolutional network

Extract at the existing computational-physical-chemistry-ml root. Use the
project's WSL virtual environment with Python 3.11+ and its installed PyTorch
build. This extension uses compare_models.py, models.txt, models/benchmark.py,
models/panel_eval.py, src/config.py and src/train_baselines.py from the repo.
Leave the earlier models and the shared data unchanged.

```bash
python3 -m pip install -r models/m20/requirements.txt
export M20_DEVICE=cpu M20_THREADS=8
python3 -m unittest models.m20.test_m20 -v
python3 -m models.m20.run_gcn manifests
python3 -m models.m20.run_gcn pilot
python3 -m models.m20.run_gcn all
python3 -m models.m20.run_external
python3 -m models.m20.verify
```

The tests use temporary data. RDKit can print a parse error during the
intentional invalid-input test. The pilot times one 500-molecule ZPVE fit
with seed 42 and the complete validation and internal test partitions.
Check fit_s, peak_gb and throughput before continuing. Graph construction
is a separate one-time cost per invocation, excluded from fit and prediction
times. RSS is monitored during fitting and scoring. The 14 GB check is
not a hard memory cap and does not measure accelerator allocations.

CPU avoids XPU discovery. Set M20_DEVICE=xpu before the pilot only if the
Intel PyTorch runtime is working. The auto setting tries XPU and falls back
on probe errors. A hung driver can block either probe. Keep the same device,
threads (1–8), package versions, inputs and code across runs. Repeat commands
to resume. Interrupted fits without a saved checkpoint restart from epoch one.

## Representation and protocol

The grouped split in results/tables/splits_grouped.csv and the IDs and groups
in data/processed/features.npz define the benchmark cohort. The runner joins
data/processed/molecules.csv by qm9_id. Rows outside that cohort are excluded
as in the descriptor benchmark. Invalid in-cohort graphs stop the run and are
listed in invalid_internal.csv or invalid_external.csv. Fix the source or
environment before continuing. Never drop failed IDs to improve coverage.

QM9 uses smiles_relaxed. The audited external panel uses its smiles field.
Each RDKit atom has element indicators, H count, degree, charge, aromaticity,
ring membership and SP/SP2 indicators. H atoms are normally implicit.
Bonds use bond order weights with unit self-loops and symmetric degree
normalization. Three residual graph convolutions of width 48 feed masked
sum and mean pooling and a scalar head. This model uses 2D connectivity
without coordinates or stereochemical features. M01–M19 use combined
descriptors. Differences therefore reflect both representation and model.

Only training labels determine target scaling. AdamW uses batches of 128,
learning rate 0.002 and weight decay 0.0001. Validation RMSE selects the
best epoch with patience 10 and a maximum of 80. All six nested sizes and
five seeds use the shared manifests. Each of the five properties is fitted
separately. No global comparison runs.

Run external scoring after internal completion using the existing audited
data/processed/external panel. Shared checks read descriptors for the audit
only. All approved rows use the corresponding saved internal model.
Keep results/M20_gcn/local/ private and intact. Load only trusted checkpoints.
The included results/M20_gcn/.gitignore excludes local files. Check status.json
and external/status.json for measured, missing and failed runs. Expect 150
internal and 150 external rows in metrics.csv, plus gcn_summary.csv and
learning_curves.csv. The verify command checks both splits from local files
without training or updating results.
