# Computational Physical Chemistry ML

Molecular thermodynamics and electronic structure using machine learning.

## Research question

How much predictive information do atomic composition, molecular connectivity and
three-dimensional geometry provide for QM9 molecular properties? The primary
targets are zero-point vibrational energy (ZPVE), constant-volume molar heat
capacity (Cv), and dipole moment. HOMO–LUMO gap and isotropic polarizability are
secondary targets. C7H10O2 provides a fixed-composition isomer case study.

## Setup (WSL, Python 3.11 or 3.12 recommended)

Run from the existing repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Initial workflow

```bash
python -m src.download_data
python -m src.prepare_data
python -m src.eda
python -m src.thermodynamics
python -m src.features
python -m src.train_baselines
```

For an optional smoke test, replace the preparation command with
`python -m src.prepare_data --limit 2000`. It is a convenience subset, not a
representative scientific sample; rerun full preparation and every subsequent
stage before reporting research results.

Optional nonlinear baseline (can be expensive):
`python -m src.train_baselines --forest --max-train 10000`.
This caps training for every feature set/model equally and overwrites the grouped
results; save earlier results separately if comparing. Full-formula holdout:
`python -m src.train_baselines --mode formula_holdout`.

## Data provenance

QM9 original XYZ dataset (Ramakrishnan et al., Scientific Data 1, 140022, 2014):
https://doi.org/10.1038/sdata.2014.22
Dataset collection: https://doi.org/10.6084/m9.figshare.c.978904.v5

The downloader saves SHA-256 hashes and file sizes for local provenance. Hashes
are computed locally, not authenticated against publisher-supplied checksums.
The standard exclusion list removes 3,054 records from 133,885; full preparation
requires exactly 130,831 remaining records. RDKit parse/composition failures are
listed separately and excluded from all feature comparisons. No data are committed.

## Science and feature design

QM9 values are computational DFT reference labels, not experimental measurements.
Geometry-based features use the supplied optimized geometries, so this is not
prediction from a SMILES string alone. The harmonic/RRHO thermodynamic check is
a consistency calculation, not independent experimental validation. Frequencies
are never ML inputs.

Composition: C/H/F/N/O count vectors.
Chemistry: composition plus RDKit molecular weight, TPSA, donor/acceptor counts,
ring/rotatable-bond counts, fraction sp3, double/triple bonds, four SMARTS group
counts and a 512-bit Morgan fingerprint (radius 2) from relaxed SMILES.
Physics: composition plus 29 padded Coulomb eigenvalues (distances in angstrom),
unweighted radius of gyration, and interatomic distance mean/std/min/max.
Combined: union of the preceding feature sets with composition included once.
Coulomb eigenvalues are invariant under atom permutations and rigid transforms
but are not necessarily a unique structural representation.

All features are strictly separated from reference properties, orbital energies,
Mulliken charges and vibration data. All comparisons share identical molecules
and splits. Grouping by non-isomeric canonical SMILES prevents the same
connectivity group from occurring in multiple partitions. The grouped split is
approximately 70/15/15 by groups, not exactly by molecules. It measures
in-distribution performance. Formula holdout reserves every C7H10O2 molecule;
it tests transfer to an unseen composition, not arbitrary chemistry.

Ridge alpha is a fixed initial baseline (10), not optimized. Standardization is
fitted on training only. A training mean predictor is a sanity baseline.
Optional random forest is also fixed, not tuned. Use validation for future model
selection and keep test results reserved for final reporting. Multi-seed and
external validation are future work.

## Outputs and next steps

See `results/tables` and `results/figures`. Raw energies retain Hartree units;
ZPVE is also converted to kcal/mol and gap to eV. Cv uses cal/(mol K), dipoles
Debye, polarizabilities bohr^3. The target units are recorded with metrics.
The EDA isomer table counts retained records, not guaranteed unique constitutional
isomers; compare the observed number with the original paper's 6,095 isomers
before exclusion. Thermodynamic residuals are not expected to vanish exactly
because of numerical rounding and possible convention differences.

Next: inspect errors/failures, freeze split and dataset versions; validate units;
perform repeated-seed, nonlinear and advanced-model experiments; analyze isomer
structure–property patterns and report scope. Do not claim accuracy before
running and inspecting the actual dataset.

## Privacy

Keep the GitHub repository private. Set the Git author email to your exact
GitHub-provided noreply address using repository-local Git config, not your
personal email. Inspect the commit before pushing. The archive contains neither
credentials nor an actual Git configuration.
