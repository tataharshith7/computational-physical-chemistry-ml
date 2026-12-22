# Independent evaluation for M05

Extract this add-on at the repo root after installing M05. Existing training
code and checkpoints remain unchanged. Test with synthetic data at any time.

    python3 -m unittest models.m5.test_external -v

Prepare data/processed/external/ with the following local files.

* features.npz contains 1-D string arrays ids and groups, plus composition,
  chemistry and physics blocks in the exact QM9 feature order (565 columns).
  Use the same preprocessing, physical conventions and connectivity group
  algorithm as QM9. Supply raw descriptors. The saved pipeline scales them.
* molecules.csv contains id and the compatible target columns named in the
  example. Include one row per ID and at least two molecules. Use one fixed
  evaluation cohort across models. Exclude missing labels before freezing.
* Copy models/m5/audit.example.json to audit.json. Enter the dataset name
  and version, remove unavailable targets and verify units, computational
  reference methods, temperature, definitions and descriptor compatibility.
  Audit connectivity manually as well. Set flags true only after those
  checks and all 20 configurations are frozen. Flags are user attestations.
  The script separately rejects matching group strings across all QM9 splits.

Run from the root after internal training with trusted checkpoints only.

    python3 -m models.m5.run_external

Results under results/M05_pls/ include metrics.csv (split external),
external/manifest.json and external/status.json. Local predictions go to
local/<size>/<seed>/<target>/external/. fit_s comes from the original fit.
peak_gb measures the external process during evaluation. Repeat the same
command to resume. Input hashes are frozen after the first accepted evaluation.
Do not tune using external scores. No comparisons run automatically.

For M06 through M19 reuse models.external_eval.run with a compatible runner
and saved pipeline, adapting the scorer if the checkpoint format differs.
M20 needs a graph reader and scorer for the same molecule IDs.
