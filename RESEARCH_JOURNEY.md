# Research journey

## Stage 0: Project setup
- Objective: compare composition, chemical connectivity and 3D molecular features.
- Primary targets: ZPVE, Cv, dipole moment.
- Secondary targets: HOMO–LUMO gap and polarizability.
- Case study: C7H10O2 isomers.

## Stage 1: Data acquisition and parsing
- [ ] Acquire the original QM9 files and record the local hashes.
- [ ] Confirm 130,831 retained molecules and correct property units.
- Observations: pending.

## Stage 2: Exploratory data analysis
- [ ] Inspect target distributions, missing values and molecular sizes.
- [ ] Inspect C7H10O2 record counts and within-formula variation.
- Observations: pending.

## Stage 3: Thermodynamic consistency
- [ ] Reconstruct ZPVE from harmonic wavenumbers.
- [ ] Reconstruct Cv at 298.15 K with ideal-gas RRHO.
- [ ] Inspect residuals and outliers; document assumptions.
- Observations: pending.

## Stage 4: Molecular representations
- [ ] Inspect failed relaxed SMILES conversions and composition mismatches.
- [ ] Verify permutation, rotation and translation invariance of physics features.
- Observations: pending.

## Stage 5: Initial ML baselines
- [ ] Compare training-mean and Ridge across the four representations.
- [ ] Compare grouped and full-formula holdout results.
- [ ] Use validation results for subsequent model improvements.
- Observations: pending.

## Later stages
- Nonlinear models and repeated seeds; isomer interpretation; generalization and
  research report. Record actual results, rather than anticipated outcomes.
