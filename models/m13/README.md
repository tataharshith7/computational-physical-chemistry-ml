# M13 · XGBoost

Extract at the repository root. Use the M12 WSL environment with NumPy, pandas, SciPy, scikit-learn, threadpoolctl, psutil and joblib. The archive adds only this module and a Git ignore file under results/M13_xgboost/. It relies on the existing models.txt, compare_models.py, models.benchmark, models.panel_eval, src.config and src.train_baselines.

## Workflow

Use the grouped split at results/tables/splits_grouped.csv, the existing data/processed/features.npz and molecules.csv, and the audited panel in data/processed/external/ containing audit.json, features.npz, structures.npz and molecules.csv.

```bash
source .venv/bin/activate
python3 -m pip install -r models/m13/requirements.txt
python3 -m unittest models.m13.test_m13 -v &&
python3 -m models.m13.run_xgboost manifests &&
python3 -m models.m13.run_xgboost pilot
```

Review fit_s and peak_gb in metrics.csv. The 500-molecule pilot uses ZPVE and seed 42 and counts toward the full grid. The 14 GB RSS monitor detects overruns but cannot enforce a hard memory cap. Large runs may require considerably more time and RAM.

```bash
python3 -m models.m13.run_xgboost all &&
python3 -m models.m13.run_external &&
python3 -m models.m13.verify
```

Alternatively run python3 -m models.m13.run_all with both datasets ready. Repeat to resume with unchanged inputs, code and environment. Keep local/ intact and load only trusted checkpoints. Verification needs local files. The process locks use Linux fcntl.

## Method and outputs

Fit each target independently on the 565 combined descriptors, using the six shared nested sizes and five seeds. CPU execution uses two OpenMP threads and one BLAS thread. Histogram bins are learned on training rows. No scaling or automatic validation split is used. Depth is capped at 6 with 128 bins and a learning rate of 0.08. Stop after 25 rounds without improved validation RMSE or at 300 rounds. Prediction uses the best prefix of the saved ensemble. Internal test and external labels never select iterations.

Inspect xgboost_summary.csv for zero-based best_iteration, trees_used, XGBoost version and cap hits. The validation curve for each fit is in local/<size>/<seed>/<target>/diagnostics.json. The shared recorder writes metrics.csv. The external stage reuses each saved model. Verification checks all 300 rows against checkpoint hashes, split hashes and scores recomputed from saved predictions. No global comparison runs.

The requirements file adds the CPU build for Linux x86-64 to the existing project environment. Avoid installing both xgboost and xgboost-cpu in the same environment. Keep the same version for checkpoint loading. The integration test uses temporary synthetic inputs with a smaller grid and fewer boosting rounds. Its scores are never added to benchmark results.
