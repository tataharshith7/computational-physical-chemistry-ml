# M19 · Fourier feature neural network

Extract at the existing project root on WSL. Use Python 3.11+ and the project's
virtual environment. Keep the existing PyTorch XPU build if installed.
The test suite uses temporary synthetic data. Real runs need the same processed
features, molecules, grouped split and audited external panel as M16. Run inside the existing repository with models/benchmark.py,
models/panel_eval.py, compare_models.py, models.txt and src/ in place.

```bash
python3 -m pip install -r models/m19/requirements.txt
python3 -m unittest models.m19.test_m19 -v
export M19_DEVICE=cpu M19_THREADS=8
python3 -m models.m19.run_fourier manifests
python3 -m models.m19.run_fourier pilot
python3 -m models.m19.run_fourier all
python3 -m models.m19.run_external
```

CPU is the default. Before the pilot, set M19_DEVICE=auto to try Intel XPU
with CPU fallback on probe failure, or xpu to require it. Probing may hang
on systems with driver issues. Keep the same device, thread count (1–8),
software, code and inputs on subsequent runs. A training error stops the
run if it raises RuntimeError. There is no mid-run device switch.

The pilot fits the first 500-row ZPVE model for seed 42. The full run
includes that checkpoint. Each of 150 models uses 565 combined inputs,
512 Fourier features, 128 and 64 hidden units, SiLU and a scalar linear output. AdamW uses
0.002 learning rate, 0.0001 weight decay and batches up to 512.
Training rows determine X and y normalization. The lowest validation
RMSE selects the weights over up to 150 epochs with 15 epochs of patience.
External evaluation uses all approved panel rows without refitting.

Under results/M19_fourier_network, inspect status.json and external/status.json
for 150 measured each, metrics.csv for 300 rows, fourier_summary.csv for
best epochs and parameters, and learning_curves.csv for epoch RMSE in
each target's original units. Run the same commands to resume. Completed
jobs are verified and skipped. An interrupted fit restarts from epoch one.
Keep local/ intact and private. Load only your own trusted checkpoints.
The 14 GB check monitors process RSS and cannot enforce a hard RAM or
GPU memory cap. No global comparison is run.


## Fixed encoding

For a standardized row x of width d, draw a d by 256 matrix W once
per fit with independent normal entries of standard deviation 1/(2√d).
The length scale is 2√d in standardized Euclidean units. The model uses
[sin(xW), cos(xW)] with phases in radians. These settings are fixed
before training. Each seed reuses the same projection across sizes and
targets. The checkpoint stores W, both scalers and the selected weights.
The summary records the seed, length scale and frequency standard deviation.
M08 fits a ridge readout. M19 learns a nonlinear readout with two hidden layers.

Run external scoring after internal training on the existing audited panel.
Use the same commands to verify completed jobs. Keep the entire local/
directory out of Git. The included ignore file covers it and the lock.
