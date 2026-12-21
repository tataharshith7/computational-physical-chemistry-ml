# M03 Lasso for QM9

Extract into the existing project root at commit 3856666 or a compatible revision.
Keep the M01/M02 environment, processed features.npz, molecules.csv and
results/tables/splits_grouped.csv. Install psutil if missing. Use a working Intel
GPU driver in WSL and a PyTorch XPU build. If torch.xpu.is_available() is
already true, skip the torch installation.

```bash
source .venv/bin/activate
python3 -m pip install torch --index-url https://download.pytorch.org/whl/xpu
python3 -c "from models.m3.lasso import require_xpu; print(require_xpu())"
python3 -m unittest models.m3.test_lasso -v
python3 -m models.m3.run_lasso pilot
```

Check results/M03_lasso/local/500/42/zpve_kcal_mol/diagnostics.json and
the printed timing and memory before proceeding. Then run or resume with

```bash
python3 -m models.m3.run_lasso all
```

One target and training subset at a time. The shared nested splits give
150 internal evaluations including the pilot. No external evaluation or
model comparison runs. Keep local/ intact to resume. Commit the included
results/M03_lasso/.gitignore to exclude local checkpoints and predictions.
The runner checks process RSS against 14 decimal GB at checkpoints, with
sampled monitoring, not a hard system limit. GPU memory is separate.

## Solver

The objective is squared residual sum divided by 2n plus alpha times
the L1 norm of the coefficients. Center y and standardize all 565 inputs
on training rows only. Compute Gram statistics and convergence certificates
on CPU in float64. Run the accelerated proximal updates for nine alpha
values together on Intel XPU in float32, with a restart every 256 steps.
Validation and test matrix products also run on XPU. CPU execution is
available for unit testing only in the supplied workflow.

Alpha ranges from the zero-solution threshold down to 0.0001 times
that threshold. Select minimum validation RMSE among converged candidates.
Inspect the path for gaps exceeding 1e-5 times centered target variance,
especially if only the intercept model converged. The iteration cap is
16384. Review the path before treating pilot performance as representative.
The configuration is frozen on first run. Keep the same code, dependencies
and data when resuming. Only load trusted local joblib bundles.
