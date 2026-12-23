# Predicting molecular properties with machine learning

**Harshith Tata** · Computational physical chemistry

[Read the research report](reports/Molecular_Benchmark.pdf) · [Explore all 6,000 evaluations](reports/seed_metrics.csv) · [Compare all models](results/comparison.md)

How does the choice of model change with the molecular property and the amount of training data? This study compares 20 algorithms on five QM9 properties, six nested training sizes and five random seeds.

**ResNet ranked first on the full internal benchmark for every seed.** Its mean rank was 2.16, followed by XGBoost (3.20) and GCN (3.96). When all six training sizes receive equal weight, XGBoost leads with a mean rank of 3.35.

## Which model should I use?

For 90,790 training molecules and 19,452 held-out QM9 molecules, the lowest five-seed mean errors were

| Property | Model | RMSE | Absolute L2 | Unit |
|---|---|---:|---:|---|
| Zero-point vibrational energy | ResNet | 0.3448 | 48.08 | kcal/mol |
| Constant-volume heat capacity | ResNet | 0.3243 | 45.23 | cal/(mol K) |
| Dipole moment | GCN | 0.7164 | 99.91 | D |
| HOMO–LUMO gap | GCN | 0.2440 | 34.03 | eV |
| Isotropic polarizability | ResNet | 0.6433 | 89.72 | bohr³ |

GCN leads for dipole moment and orbital gap. ResNet leads on the other three properties. The graph model uses a different representation, so the comparison includes both architecture and input information.

## Reading the evidence

- **Experimental design** — 90,790 training, 19,457 validation and 19,452 internal test molecules. Nested training sizes are 500, 2,000, 8,000, 32,000, 64,000 and 90,790. Seeds are 42, 123, 456, 789 and 2026.
- **Ranking** — rank RMSE within each property, seed, size and split. Average tied positions, then average ranks across properties and seeds. This gives equal weight to properties with different units. Lower is better.
- **Error definition** — absolute residual L2 equals RMSE × √N for N evaluated molecules. Both induce the same ordering within each comparison. Relative L2 would require reference norms.
- **Scope** — 3,000 trained configurations each contribute one internal and one external evaluation. The test set has been inspected. Seed variation describes repeatability on the same test molecules.
- **External evidence** — XGBoost leads on the eight-molecule SmallMoleculeTransfer-v1 panel at full size. Treat this result as exploratory pending broader validation and independent checks of molecular overlap and reference methods.

## Reproduce the comparison from saved metrics

Run from the repository root. The first command uses the Python standard library. The PDF builder uses DejaVu Sans fonts from the standard Ubuntu font directory.

```bash
python3 compare_models.py --final
python3 -m pip install numpy pandas reportlab
python3 build_report.py
```

The report builder reproduces the study at commit `efd4294`. Tables and curves use the saved metrics. Narrative findings, panel sizes and study labels are specific to this snapshot and require review if inputs change.

The [model list](models.txt) maps numeric IDs to result folders. Each folder contains a metrics CSV. The [seed table](reports/seed_metrics.csv) includes RMSE, absolute L2, rank, MAE, R², training time, inference time and peak memory. The PDF includes full-size seed tables for both splits. The CSV covers every training size.

## Original data preparation and baseline experiments

### Setup (WSL, Python 3.11 or 3.12 recommended)

Run from the existing repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

### Initial workflow

```bash
python3 -m src.download_data
python3 -m src.prepare_data
python3 -m src.eda
python3 -m src.thermodynamics
python3 -m src.features
python3 -m src.train_baselines
```

For an optional smoke test, replace the preparation command with
`python3 -m src.prepare_data --limit 2000`. It is a convenience subset, not a
representative scientific sample; rerun full preparation and every subsequent
stage before reporting research results.

Optional nonlinear baseline (can be expensive):
`python3 -m src.train_baselines --forest --max-train 10000`.
This caps training for every feature set/model equally and overwrites the grouped
results; save earlier results separately if comparing. Full-formula holdout:
`python3 -m src.train_baselines --mode formula_holdout`.

### Data provenance

QM9 original XYZ dataset (Ramakrishnan et al., Scientific Data 1, 140022, 2014):
https://doi.org/10.1038/sdata.2014.22
Dataset collection: https://doi.org/10.6084/m9.figshare.c.978904.v5

The downloader saves SHA-256 hashes and file sizes for local provenance. Hashes
are computed locally, not authenticated against publisher-supplied checksums.
The standard exclusion list removes 3,054 records from 133,885; full preparation
requires exactly 130,831 remaining records. RDKit parse/composition failures are
listed separately and excluded from all feature comparisons. The raw QM9 download is separate from the saved benchmark results.

### Science and feature design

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

