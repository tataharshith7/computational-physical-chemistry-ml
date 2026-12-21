# M04 Elastic Net for QM9

Extract at the project root. Reuse the M03 environment, processed features.npz,
molecules.csv and results/tables/splits_grouped.csv. Run from WSL.

```bash
source .venv/bin/activate
python3 -c "from models.m4.elastic_net import require_xpu; print(require_xpu())"
python3 -m unittest models.m4.test_elastic_net -v
python3 -m models.m4.run_elastic_net pilot
cat results/M04_elastic_net/local/500/42/zpve_kcal_mol/diagnostics.json
```

Inspect the pilot timing, memory and convergence before running the remaining jobs.
If only zero-coefficient candidates converge, investigate before continuing.
Run or resume with `python3 -m models.m4.run_elastic_net all`. The 150 internal
jobs include the pilot. Leave external testing and comparison for later.

## Method

Minimize squared residuals divided by 2n plus alpha times
(rho times the L1 norm + (1-rho) times half the squared L2 norm).
Center each target and standardize the 565 combined descriptors using training
rows only. For rho in 0.1, 0.5, 0.9, use nine alpha values from the zero-solution
threshold max(abs(X.T @ y / n)) / rho down to 0.0001 times that value.
Select minimum validation RMSE among converged candidates. Record nonzero
counts, iterations, gaps and validation RMSE in each local diagnostics.json.

CPU float64 Gram statistics and Fenchel gaps support float32 Intel XPU
proximal updates and predictions. Restart every 256 iterations, up to 16384.
Stop each candidate at a gap of 1e-5 times training target variance with
a variance floor of 1e-15. CPU fits are for tests only. The runner requires XPU.
The process checks RSS against 14 decimal GB at checkpoints. Sampling cannot
enforce a hard limit. GPU allocations are separate.

Keep results/M04_elastic_net/local/ for resume and later external evaluation.
Only load trusted local joblib files. Keep code, data and environment fixed
after the pilot. Commit the supplied .gitignore with the code. The runner
records metrics through compare_models.record without generating comparisons.
