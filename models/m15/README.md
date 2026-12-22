# M15 · CatBoost regression

Extract at the root of computational-physical-chemistry-ml. This extension uses
the existing models.txt, compare_models.py, models/benchmark.py, models/panel_eval.py,
src/config.py and src/train_baselines.py. Keep the prepared QM9 inputs, grouped
split and audited external panel from the previous stages.

## WSL

Run from the repository root in the project environment.

```bash
source .venv/bin/activate
export M15_THREADS=8
python3 -m pip install --only-binary=catboost -r models/m15/requirements.txt
python3 -m unittest models.m15.test_m15 -v
python3 -m models.m15.run_catboost pilot
python3 -m models.m15.run_catboost all
python3 -m models.m15.run_external
python3 -m models.m15.verify
```

After the tests, the single command below runs the same stages with an upfront
check of both datasets. Repeat it to resume. Only use trusted local checkpoints.

```bash
python3 -m models.m15.run_all
```

Choose 1–8 CPU threads before the first pilot and keep that value on resume.
Use 2 or 4 for a lighter load. No GPU probe is performed. Only one fit runs at
a time. The 14 GB RSS check detects excess use and cannot enforce a hard cap.
Keep the software versions and input files fixed. If a run stops, review
status.json and any local failure.json before retrying. A changed fingerprint
or checkpoint requires investigation.

## Protocol

The pilot is the 500-molecule ZPVE fit with seed 42. It counts toward the 150
fits across five targets, five seeds and six sizes. Training uses the shared
nested QM9 IDs and all 565 combined descriptors in composition, chemistry,
physics order. CatBoost learns numerical borders from the training set.
Depth is 6, learning rate 0.08, maximum rounds 300, patience 25. Validation
RMSE chooses the retained tree count. Each external evaluation reuses the
corresponding fitted model. The global comparison is left untouched.

## Outputs

All benchmark files go under results/M15_catboost/. The metrics.csv file should
contain 150 internal and 150 external rows. Verification checks coverage,
checkpoint digests, ID hashes and metrics recalculated from saved predictions.
catboost_summary.csv reports one-based best iterations. feature_importance.csv
reports CatBoost PredictionValuesChange by zero-based column and descriptor
block. These scores describe the model and do not establish causality.

Native file logging is disabled. Training and validation curves are stored
in local/<size>/<seed>/<target>/diagnostics.json. Keep local/ in place for
resume and verification. The included .gitignore excludes it and the lock file.
