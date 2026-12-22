# M14 CPU-only update

This version replaces the GPU probe entirely, even for legacy backend commands.
Default is 8 threads. For a conservative first run, use the following in WSL.

```bash
export M14_THREADS=2
```

Keep the same thread count across sessions for this run. Choose 1 through 8
before the first pilot. If results/M14_lightgbm/config.json already exists
from an older version, preserve the old run separately before a fresh pilot.
The old device check alone did not create a run configuration.

## Installation and training

Extract at the project root. Uses the existing compare_models.py, models.txt,
models/benchmark.py, models/panel_eval.py, src/config.py and src/train_baselines.py.
Keep the project environment and versions fixed when resuming. On WSL, a missing
libgomp.so.1 can be resolved with sudo apt install libgomp1.

Run in the activated project environment with the prepared QM9 descriptors,
molecules, grouped split and audited external panel from previous models.

```bash
python3 -m pip install -r models/m14/requirements.txt
python3 -m unittest models.m14.test_backend models.m14.test_m14 -v
python3 -m models.m14.run_lightgbm pilot
python3 -m models.m14.run_lightgbm all
python3 -m models.m14.run_external
python3 -m models.m14.verify
```

Alternatively, after tests use `python3 -m models.m14.run_all` to preflight both
datasets and run the four stages. Repeat to resume. Keep local files in place.
Only load trusted checkpoints. Verification requires the local prediction files.
A changed configuration or damaged checkpoint stops the run. Check status.json
and the affected local run's failure.json before retrying.

The pilot uses 500 training molecules, seed 42 and ZPVE. It counts toward
150 fits across five targets, six training sizes and five seeds. The validation
set selects the first minimum RMSE within 300 rounds with patience 25.
The native CPU learner uses up to eight threads, 31 leaves, depth 6 and minimum leaf
size 20. The 14 GB process RSS check detects excess usage but cannot enforce
a hard memory cap. Each external evaluation reuses its internal checkpoint.

Outputs in results/M14_lightgbm/ include metrics.csv (300 rows when complete),
lightgbm_summary.csv (one-based best iteration), feature_importance.csv
(zero-based global and within-block indices, total gain and split count),
configuration, manifests and status. Importance is model-specific and does
not establish causality. Per-fit validation curves are in local/<size>/<seed>/
<target>/diagnostics.json. The included results subdirectory ignore file keeps
local checkpoints, predictions and lock files out of Git. No comparison runs.
