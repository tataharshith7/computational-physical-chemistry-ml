# M12 · Histogram Gradient Boosting

Extract at the repository root. Use the M11 WSL environment with NumPy, pandas, SciPy, scikit-learn, threadpoolctl, psutil and joblib. The archive adds only this module and a Git ignore file under results/M12_hist_gradient_boosting/. It relies on the existing models.txt, compare_models.py, models.benchmark, models.panel_eval, src.config and src.train_baselines.

## Workflow

Use the grouped split at results/tables/splits_grouped.csv, the existing data/processed/features.npz and molecules.csv, and the audited panel in data/processed/external/ containing audit.json, features.npz, structures.npz and molecules.csv.

```bash
source .venv/bin/activate
python3 -m unittest models.m12.test_m12 -v &&
python3 -m models.m12.run_hist_gradient_boosting manifests &&
python3 -m models.m12.run_hist_gradient_boosting pilot
```

Review fit_s and peak_gb in metrics.csv. The 500-molecule pilot uses ZPVE and seed 42 and counts toward the full grid. The 14 GB RSS monitor detects overruns but cannot enforce a hard memory cap. Large runs may require considerably more time and RAM.

```bash
python3 -m models.m12.run_hist_gradient_boosting all &&
python3 -m models.m12.run_external &&
python3 -m models.m12.verify
```

Alternatively run python3 -m models.m12.run_all with both datasets ready. Repeat to resume with unchanged inputs, code and environment. Keep local/ intact and load only trusted checkpoints. Verification needs local files. The process locks use Linux fcntl.

## Method and outputs

Fit each target independently on the 565 combined descriptors, using the six shared nested sizes and five seeds. CPU execution uses two OpenMP threads and one BLAS thread. Histogram bins are learned on training rows. No scaling or automatic validation split is used. Each tree has at most 15 leaves. Score stages 1 through 150 on shared validation RMSE and retain the earliest minimum. If the selected stage precedes the cap, refit on the same training rows with the same seed and verify its validation RMSE. Fit time includes selection and any refit. Internal test and external labels never select iterations.

Inspect hist_gradient_boosting_summary.csv for selected iterations and cap hits. The validation curve for each fit is in local/<size>/<seed>/<target>/diagnostics.json. The shared recorder writes metrics.csv. The external stage reuses each saved model. Verification checks all 300 rows against checkpoint hashes, split hashes and scores recomputed from saved predictions. No global comparison runs.
