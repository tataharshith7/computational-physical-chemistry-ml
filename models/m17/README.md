# M17 · Residual neural network

Extract at the existing project root on WSL. Use Python 3.11+ and the project's
virtual environment. Keep the existing PyTorch XPU build if installed.
The test suite uses temporary synthetic data. Real runs need the same processed
features, molecules, grouped split and audited external panel as M15.

```bash
python3 -m pip install -r models/m17/requirements.txt
python3 -m unittest models.m17.test_m17 -v
export M17_DEVICE=cpu M17_THREADS=8
python3 -m models.m17.run_resnet manifests
python3 -m models.m17.run_resnet pilot
python3 -m models.m17.run_resnet all
python3 -m models.m17.run_external
python3 -m models.m17.verify
```

CPU is the default. Before the pilot, set M17_DEVICE=auto to try Intel XPU
with CPU fallback on probe failure, or xpu to require it. Probing may hang
on systems with driver issues. Keep the same device, thread count (1–8),
software, code and inputs on subsequent runs. A training error stops the
run if it raises RuntimeError. There is no mid-run device switch.

The pilot fits the first 500-row ZPVE model for seed 42. The full run
includes that checkpoint. Each of 150 models uses 565 combined inputs,
a 106-unit SiLU stem, two additive skip blocks (106 → 48 → SiLU → 106)
and a scalar linear output. The 80,763 trainable parameters are six fewer
than the M16 MLP’s 80,769. Both counts appear in resnet_summary.csv. AdamW uses
0.002 learning rate, 0.0001 weight decay and batches up to 512.
Training rows determine X and y normalization. The lowest validation
RMSE selects the weights over up to 150 epochs with 15 epochs of patience.
External evaluation uses all approved panel rows without refitting.

Under results/M17_resnet, inspect status.json and external/status.json
for 150 measured each, metrics.csv for 300 rows, resnet_summary.csv for
best epochs and parameters, and learning_curves.csv for epoch RMSE in
each target's original units. Run the same commands to resume. Completed
jobs are verified and skipped. An interrupted fit restarts from epoch one.
Keep local/ intact and private. Load only your own trusted checkpoints.
The 14 GB check monitors process RSS and cannot enforce a hard RAM or
GPU memory cap. No global comparison is run.

