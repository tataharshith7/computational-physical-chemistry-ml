# M06 SGD regression

Extract the archive in the existing repository root. The shared benchmark, external evaluator and previously prepared datasets must be present. From the activated WSL environment run

```bash
python3 -m unittest models.m6.test_m6 -v &&
M06_DEVICE=xpu python3 -m models.m6.run_all
```

The tests use isolated synthetic data on CPU. The second command checks input availability, runs the pilot and remaining internal fits, validates and scores the external panel using models.panel_eval from the same checkpoints, then recomputes all metrics from saved predictions. An explicit xpu request fails if unavailable. Set M06_DEVICE=cpu for a CPU benchmark. Keep the same device and software versions when resuming. Without an override the runner selects XPU if available and CPU otherwise.

For separate stages use the following commands with the same environment throughout.

```bash
export M06_DEVICE=xpu
python3 -m models.m6.run_sgd manifests
python3 -m models.m6.run_sgd pilot
python3 -m models.m6.run_sgd all
python3 -m models.m6.run_external
python3 -c 'from models.m6.run_all import verify; verify()'
```

Inputs are results/tables/splits_grouped.csv, data/processed/{features.npz,molecules.csv} and data/processed/external/{features.npz,molecules.csv,structures.npz,audit.json}. Use the same files as M05. When its external manifest is present, the runner checks all four external files against it.

The model standardizes descriptors and targets on each training subset. Mini-batches of 256 use seeded permutations, decaying step sizes, gradient clipping and L2 on weights. Four combinations of starting rate and penalty compete by validation RMSE in original units. The best epoch is retained. Each fit stops after 12 epochs without improvement or 100 epochs. Inspect diagnostics.json for validation curves and stopping reasons. This limit does not guarantee convergence.

All outputs live under results/M06_sgd/. Expect 150 internal and 150 external rows in metrics.csv. Run the same command after an interruption. A changed frozen configuration or damaged checkpoint raises an error. Keep local/ private and load only trusted checkpoints. The reported memory peak covers process RSS, excluding separate accelerator allocations. The eight-molecule panel is a small transfer check. No comparison report is generated.
