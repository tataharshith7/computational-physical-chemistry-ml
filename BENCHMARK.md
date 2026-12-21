# Thermodynamics benchmark

Open Model_Chats.html locally and start M01 first. Each results/M*/CHAT.md contains the same opening message for that model. Run python3 compare_models.py from the repository root for progress and python3 compare_models.py --final after the external evaluation. The final check requires 300 rows per model. Always regenerate after updates. The script compiles metrics supplied by model runners and does not train models.

Use compare_models.record(folder, **row) once per unique key. The folder is a name from models.txt. Read existing keys before resuming. Each model writes metrics.csv inside its own directory. Save configuration, package versions, split manifests and device information with the run. Keep large outputs local.

Required columns

target, n_train, seed, split, train_hash, eval_hash, checkpoint_hash, mae, rmse, r2, fit_s, predict_ms_per_molecule, peak_gb

Use the target keys in compare_models.units, numeric n_train and seed, and internal or external for split. For train_hash and eval_hash use SHA-256 of sorted unique string IDs prefixed with dataset name and slash, joined with newline without a trailing newline, UTF-8 encoded. Use SHA-256 of the saved fitted pipeline bundle for checkpoint_hash. Hash consistency does not prove absence of leakage. Audit connectivity overlap, units, temperature and reference methods before external use.

Measure MAE and RMSE in original units and R² on the complete evaluation partition. Log wall seconds for fitting, mean inference milliseconds per molecule and peak process-tree resident memory in decimal GB including workers. Monitor system memory separately. Compare seed variability descriptively. Do not combine the old exploratory Ridge tables with the new benchmark. The final scientific discussion should explain learning curves, external errors, computational cost and representation differences.
