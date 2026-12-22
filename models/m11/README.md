# M11 · Extra Trees regression

Extract the archive at the root of computational-physical-chemistry-ml. It adds only models/m11 and a results-specific Git ignore file. Use the existing M10 WSL environment with NumPy, pandas, SciPy, scikit-learn >= 1.4, joblib and psutil. The shared models.benchmark, models.panel_eval, compare_models, models.txt, src.config and src.train_baselines modules stay in place.

## Run in stages

Use the existing grouped split in results/tables/splits_grouped.csv and the existing data/processed/features.npz and molecules.csv. External evaluation needs the four audited files in data/processed/external (audit.json, features.npz, structures.npz and molecules.csv).

```bash
source .venv/bin/activate
python3 -m unittest models.m11.test_m11 -v &&
python3 -m models.m11.run_extra_trees manifests &&
python3 -m models.m11.run_extra_trees pilot
```

Check fit_s and peak_gb in results/M11_extra_trees/metrics.csv. The pilot uses 500 molecules, seed 42 and ZPVE. It counts toward the full grid. Allow space for 150 compressed checkpoints. The 14 GB process RSS check detects excess memory use but cannot enforce a hard allocation limit. Larger runs can need substantially more memory and time than the pilot.

```bash
python3 -m models.m11.run_extra_trees all &&
python3 -m models.m11.run_external &&
python3 -m models.m11.verify
```

With both datasets ready, python3 -m models.m11.run_all handles the pilot, remaining training, external scoring and verification. Repeat to resume. Keep the same software, inputs, code and local files. Load only trusted checkpoints. Do not launch concurrent M11 runs.

## Protocol

For each of five targets, use nested subsets of 500, 2000, 8000, 32000, 64000 and 90790 rows for each seed (42, 123, 456, 789, 2026). Use 565 combined composition, chemistry and physics descriptors without scaling. Each fit uses only the designated training IDs.

Match M10 with two sequential 100-tree candidates, squared error, maximum depth 16, sqrt feature sampling and minimum leaf sizes 1 and 5. ExtraTreesRegressor draws random candidate thresholds for sampled features at a node and chooses the best valid candidate by impurity reduction. Bootstrap is disabled, so each tree receives the complete training subset once. The two changes from M10 affect interpretation jointly. Use two CPU training threads and one prediction thread. Select by lowest validation RMSE in original units, breaking ties by fewer leaves, shallower depth and larger minimum leaf size. Score the same selected checkpoint on both test sets.

## Outputs

Under results/M11_extra_trees, metrics.csv contains 150 internal and 150 external rows when complete. External rows reuse internal fit time. extra_trees_summary.csv contains the selected settings and validation scores. Inspect status.json and external/status.json for coverage. The local directory contains predictions, candidate diagnostics, failures and checkpoints. Keep the included .gitignore so these stay local. Verification checks train, evaluation and checkpoint hashes and recomputes MAE, RMSE and R² from saved predictions. No global comparison runs.
