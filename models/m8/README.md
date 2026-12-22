# M08 · Random Fourier features with Ridge regression

Extract at the WSL project root. Reuse the M07 environment, models.txt, compare_models.py, models.benchmark, models.panel_eval and src modules. Keep the existing prepared QM9 descriptors, molecules, grouped split and audited common external panel. No new required packages.

## Run

```bash
source .venv/bin/activate
python3 -m unittest models.m8.test_m8 -v &&
python3 -m models.m8.run_rff_ridge manifests &&
python3 -m models.m8.run_rff_ridge pilot &&
python3 -m models.m8.run_rff_ridge all &&
python3 -m models.m8.run_external &&
python3 -m models.m8.verify
```

Alternatively run `python3 -m models.m8.run_all` after the tests. It requires both datasets. Repeat the same commands after interruption. Keep the code, environment, inputs, device and local files unchanged. Only load your own trusted checkpoints.

## Method

For each training subset and target, standardize inputs and target using training statistics. Evaluate eight settings on validation RMSE in original units. Gamma is 0.1 or 0.5 divided by the number of varying descriptors (minimum denominator 1). Try 256 and 512 seeded RBFSampler components and Ridge penalties 0.001 and 0.1. Save the winning scaler, target statistics, sampler and regressor together. The pilot uses 500 molecules, seed 42 and ZPVE and counts towards the total.

Automatic device selection uses PyTorch Intel XPU if available for float32 batched Fourier projection. CPU projection uses scikit-learn. Ridge uses CPU Cholesky. Set `export M08_DEVICE=cpu` or `export M08_DEVICE=xpu` before the first pilot to force a backend. Unit tests use CPU. If XPU fails, resolve the environment before resuming. A different device requires a fresh output directory with earlier files backed up.

One fit runs at a time. The largest training design is about 372 MB in float64 before solver copies. The 14 GB process RSS check detects excessive use after sampling, and does not cap allocations or track separate device memory.

## Outputs

Under results/M08_rff_ridge, metrics.csv should contain 150 internal and 150 external rows. Inspect status.json and external/status.json for coverage and failures. The local directory contains checkpoints, candidate diagnostics, predictions and per-run metadata required for resume and verification. Keep it on disk and out of Git. The supplied scoped .gitignore excludes local and .lock. No cross-model comparison runs here.
