# M05 Partial Least Squares

Extract at the repository root. Reuse M04's WSL environment, shared models/benchmark.py,
compare_models.py, grouped split and processed QM9 files.

    source .venv/bin/activate
    python3 -m unittest models.m5.test_pls -v
    python3 -m models.m5.run_pls pilot
    cat results/M05_pls/local/500/42/zpve_kcal_mol/diagnostics.json
    python3 -m models.m5.run_pls all

Check pilot timing and memory before all. Repeat all to resume with unchanged code
and inputs. Keep results/M05_pls/local/ and .lock out of Git. Check status.json
for measured, failed and missing jobs. External evaluation is deferred.

PLS1 fits each target separately. CPU float64 training statistics and coefficient
updates use one training-only StandardScaler. Numerical rank counts Gram eigenvalues
above max(n,p) times machine epsilon times the largest eigenvalue. Try components
1 through min(128, numerical rank, n-1), stopping early for exhausted covariance
or negligible score energy. Intel XPU float32 matrix multiplication projects all
validation candidates together and performs test inference. Choose minimum
validation RMSE, preferring fewer components on ties. Check whether the optimum
hits the search limit when interpreting results. RAM monitoring detects budget
violations but does not impose an OS memory cap.
