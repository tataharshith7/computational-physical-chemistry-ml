# M07 · Linear support vector regression

Extract at the project root in WSL. Use the same virtual environment, prepared QM9 files, grouped split and common external panel as M06. This package relies on the existing models.benchmark, models.panel_eval, src, models.txt and compare_models.py. It adds only models/m7.

## Run in stages

```bash
python3 -m unittest models.m7.test_m7 -v &&
python3 -m models.m7.run_linear_svr manifests &&
python3 -m models.m7.run_linear_svr pilot &&
python3 -m models.m7.run_linear_svr all &&
python3 -m models.m7.run_external &&
python3 -c 'from models.m7.run_all import verify; verify()'
```

Alternatively, after unit tests, run all benchmark stages with
`python3 -m models.m7.run_all`. Repeat the same command after interruption. No global comparison runs.

## Protocol

The pilot uses 500 molecules, seed 42 and ZPVE. It counts toward the 150 internal evaluations. Five targets, six nested sizes and five seeds use the shared grouped QM9 partitions. Each training subset sets the feature means and scales for 565 descriptors and the target mean and standard deviation. The CPU LIBLINEAR primal solver uses squared epsilon-insensitive loss without a kernel matrix. C and epsilon each take 0.01 and 0.1 in a four-point grid. Epsilon is in training target standard deviations. Among converged candidates, the lowest validation RMSE in original units wins, with grid order breaking ties. A convergence warning or 5,000 iterations disqualifies a candidate. If none qualify, inspect the local failure.json.

The common external panel uses the same 150 checkpoints without refitting. The reader checks the panel audit, connectivity overlap and M05 manifest when available. Interpret this small panel as a transfer check. Verification recomputes metrics from saved predictions and checks ID and checkpoint hashes.

## Outputs

Under results/M07_linear_svr/ read metrics.csv, status.json and external/status.json. Inspect local/500/42/zpve_kcal_mol/diagnostics.json for pilot decisions. Keep local/ private and load only trusted joblib files. The 14 GB process RSS check cannot guarantee a hard memory cap. Preserve the environment, inputs and code for resumption.
