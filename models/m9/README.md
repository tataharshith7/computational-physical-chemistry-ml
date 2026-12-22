# M09 · Decision tree regression

Extract at the root of computational-physical-chemistry-ml in WSL. Use the M08 environment and existing compare_models.py, models.txt, models.benchmark, models.panel_eval, src.config and src.train_baselines. No additional dependencies. Keep data/processed/{features.npz,molecules.csv}, results/tables/splits_grouped.csv and the audited data/processed/external panel in place.

```bash
source .venv/bin/activate
python3 -m unittest models.m9.test_m9 -v &&
python3 -m models.m9.run_decision_tree manifests &&
python3 -m models.m9.run_decision_tree pilot &&
python3 -m models.m9.run_decision_tree all &&
python3 -m models.m9.run_external &&
python3 -m models.m9.verify
```

Alternatively use python3 -m models.m9.run_all after testing when both datasets are ready. Repeat the commands to resume. Keep local files, inputs, software and configuration unchanged. Load only trusted checkpoints.

The pilot measures 500 training molecules, seed 42, ZPVE. It counts toward 150 internal fits selected across five targets, six sizes and five seeds. Inspect fit_s and peak_gb in metrics.csv before scaling up. Each selection fits four CPU DecisionTreeRegressor candidates sequentially using all 565 unscaled combined descriptors. Try depths 10 and 20 with minimum leaf sizes 1 and 5. Minimize validation RMSE in original units, breaking ties by fewer leaves, shallower actual depth, lower depth limit and larger minimum leaf size. No refit on validation or test rows. The sampled process RSS check detects excess use against 14 decimal GB and is not a hard allocation cap.

All outputs are under results/M09_decision_tree. tree_summary.csv records selected parameters, actual depth, leaf count and validation RMSE. Candidate diagnostics, checkpoint bundles and predictions stay under local/ and are ignored by Git. See status.json and external/status.json for coverage. The audited external panel uses the same winning checkpoints after internal completion. Verification recomputes metrics from saved arrays and checks ID and checkpoint hashes. Expect 150 internal and 150 external rows in metrics.csv. No global comparison is run.
