# M10 · Random forest regression

Extract at the root of computational-physical-chemistry-ml in WSL. Use the M08 environment and existing compare_models.py, models.txt, models.benchmark, models.panel_eval, src.config and src.train_baselines. Use scikit-learn >= 1.4 for the bootstrap index test. Keep data/processed/{features.npz,molecules.csv}, results/tables/splits_grouped.csv and the audited data/processed/external panel in place.

```bash
source .venv/bin/activate
python3 -m unittest models.m10.test_m10 -v &&
python3 -m models.m10.run_random_forest manifests &&
python3 -m models.m10.run_random_forest pilot &&
python3 -m models.m10.run_random_forest all &&
python3 -m models.m10.run_external &&
python3 -m models.m10.verify
```

Alternatively use python3 -m models.m10.run_all after testing when both datasets are ready. Repeat the commands to resume. Keep local files, inputs, software and configuration unchanged. Load only trusted checkpoints.

The pilot measures 500 training molecules, seed 42, ZPVE. It counts toward 150 internal fits selected across five targets, six sizes and five seeds. Inspect fit_s and peak_gb in metrics.csv before scaling up. Each run fits two 100-tree RandomForestRegressor candidates sequentially on 565 unscaled combined descriptors. Bootstrap training rows with replacement, consider sqrt(p) features per split, cap depth at 16 and use two CPU threads for training and one for reproducible prediction. Select minimum leaf size 1 or 5 by validation RMSE in original units. Ties favor fewer total leaves, smaller maximum observed depth and then larger minimum leaf size. No validation or test rows enter training. The sampled process RSS check detects excess use against 14 decimal GB and is not a hard allocation cap.

All outputs are under results/M10_random_forest. forest_summary.csv records selected parameters, maximum observed depth, total leaf count and validation RMSE. Candidate diagnostics, checkpoint bundles and predictions stay under local/ and are ignored by Git. See status.json and external/status.json for coverage. The audited external panel uses the same winning checkpoints after internal completion. Verification recomputes metrics from saved arrays and checks ID and checkpoint hashes. Expect 150 internal and 150 external rows in metrics.csv. No global comparison is run. Keep enough disk space for 150 compressed forest checkpoints. The pilot is a timing and memory check only. Larger training sizes can take much longer.
