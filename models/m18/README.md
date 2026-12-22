# M18 · Sinusoidal representation network (SIREN)

Extract at the existing project root on WSL. Use Python 3.11+ and the project's
virtual environment. Keep the existing PyTorch XPU build if installed.
The test suite uses temporary synthetic data. Real runs need the same processed
features, molecules, grouped split and audited external panel as M15.

```bash
python3 -m pip install -r models/m18/requirements.txt
python3 -m unittest models.m18.test_m18 -v
export M18_DEVICE=cpu M18_THREADS=8
python3 -m models.m18.run_siren manifests
python3 -m models.m18.run_siren pilot
python3 -m models.m18.run_siren all
python3 -m models.m18.run_external
```

CPU is the default. Before the pilot, set M18_DEVICE=auto to try Intel XPU
with CPU fallback on probe failure, or xpu to require it. Probing may hang
on systems with driver issues. Keep the same device, thread count (1–8),
software, code and inputs on subsequent runs. A training error stops the
run if it raises RuntimeError. There is no mid-run device switch.

The pilot fits the first 500-row ZPVE model for seed 42. The full run
includes that checkpoint. Each of 150 models uses 565 combined inputs,
128 and 64 hidden units, sine activations and a scalar linear output. AdamW uses
0.0001 learning rate, zero weight decay and batches up to 512.
Training rows determine X and y normalization. The lowest validation
RMSE selects the weights over up to 150 epochs with 15 epochs of patience.
External evaluation uses all approved panel rows without refitting.

Under results/M18_siren, inspect status.json and external/status.json
for 150 measured each, metrics.csv for 300 rows, siren_summary.csv for
best epochs and parameters, and learning_curves.csv for epoch RMSE in
each target's original units. Run the same commands to resume. Completed
jobs are verified and skipped. An interrupted fit restarts from epoch one.
Keep local/ intact and private. Load only your own trusted checkpoints.
The 14 GB check monitors process RSS and cannot enforce a hard RAM or
GPU memory cap. No global comparison is run.

## Initialization and stability

For fan-in d, first-layer weights are uniform within ±1/d with frequency
30. The second layer uses ±sqrt(6/d)/omega with omega = 1. The linear
head uses the same bound as a hidden layer with its own fan-in.
Each epoch records the mean and maximum pre-clipping gradient L2 norm,
the number of batches clipped at norm 5, and the signed change in validation
RMSE from the previous epoch (zero for epoch one). Nonfinite gradients or
RMSE fail the fit. Check siren_summary.csv for validation increases and
clipping totals. Check fit_s and peak_gb in metrics.csv after the pilot.
Use the existing repository's models/benchmark.py, models/panel_eval.py,
models.txt, compare_models.py and src modules without replacing them.
