# SmallMoleculeTransfer-v1

This is a deliberately small, independently calculated gas-phase transfer panel.
The molecules are hand-selected, neutral, closed-shell species with C, H, N,
O or F. Some contain no carbon. Use the panel to diagnose extrapolation to
small species and unusual bonds. It cannot establish general performance on
organic molecules. A large error or a high R² on a handful of molecules is
sensitive to individual cases. Report retained IDs and per-molecule residuals.
Treat all training sizes and seeds as repeated evaluations of the same cohort.

## Install and run in WSL

Extract at the project root. Keep the existing M05 code and processed QM9
files. The calculations have already been performed. The normal setup only
needs the project's existing dependencies including RDKit.

    source .venv/bin/activate
    python3 -m src.prepare_external
    cat results/external/audit.json
    python3 -m models.m5.run_panel
    cat results/M05_pls/external/status.json

Use run_panel for this model-wise workflow. The separate older run_external
command is for the all-configurations-frozen protocol. No overwrite of its
code is required. Finish M05 internal training before scoring. The runner
uses the saved internal checkpoint for each job and freezes the configuration
hash in the model's external manifest. Do not revise choices in response to
external scores. Record any such changes as exploratory. If an earlier
external manifest exists for another panel, use a fresh results namespace.

## Files and exclusions

records/ holds the source calculations. candidates/ contains unscreened
descriptors, structures and labels for inspection. Never score candidates
directly. The setup command rebuilds them through the repository's own
descriptor functions, excludes groups shared with the local QM9 benchmark
across all partitions and freezes the retained IDs. It checks canonical
non-isomeric SMILES, not every possible tautomer or resonance encoding.
It requires at least two retained groups. Inspect any unexpected removals.
Different RDKit versions may affect canonicalization. Use your QM9 environment.

The model input files go under data/processed/external/. They include
features.npz with 5 composition, 526 chemistry and 34 physics columns,
molecules.csv, audit.json and structures.npz with atomic numbers, Cartesian
coordinates in angstrom and frequencies in inverse cm. Zero atomic numbers
mark padding. Frequencies are for auditing only. Never include them or any
target columns in descriptors. M20 can build graphs from the same IDs,
SMILES and geometries. Reuse this one cohort for all models. Each future
runner needs a compatible checkpoint adapter.

The shared audit also goes in results/external/audit.json. M05 appends
external rows to results/M05_pls/metrics.csv and keeps per-molecule
predictions in results/M05_pls/local/<size>/<seed>/<target>/external/.
No external measurements or model comparisons are included in this archive.

## Reference calculations

PySCF 2.15.1 restricted B3LYPG (Gaussian-style B3LYP) with 6-31G(2df,p),
spherical functions, numerical grid level 2. The nominal level follows QM9
(https://www.quantum-machine.org/datasets/). This is a separate implementation
and differences in grids, isotope conventions, basis conventions, numerical
response and rounding may shift labels. No experimental data are used.
Initial coordinates and SMILES are in calculate.py. BFGS uses analytic
gradients, with maximum absolute component at most 2e-5 Hartree/bohr.
The analytic Hessian uses the PySCF default without grid response. All
retained harmonic modes must be positive after translation and rotation removal.
These are local stationary structures. Global minimum and electronic stability
are not guaranteed.

ZPVE in kcal/mol and ideal-gas Cv in cal/(mol K) at 298.15 K use the project's
unscaled harmonic functions. Dipole is the vector norm in Debye. The gap is
the Kohn-Sham LUMO minus HOMO energy in eV. Static electronic polarizability
in bohr cubed is one third of the dipole-response trace, calculated using
central field differences at ±0.0005 atomic units with fixed nuclei.
Audit flags describe these programmatic checks, not exact Gaussian replication.

To reproduce an individual record in a separate scratch copy with PySCF,
NumPy and SciPy installed, run e.g.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 external_source/calculate.py F2

This writes a replacement record. The original hashes deliberately reject
changed inputs. Version any regenerated panel separately.

## Selection log

Twelve candidates were attempted. FNO, OF2, NF3 and COF2 failed the
optimization gradient criterion with BFGS precision loss and were excluded.
The eight accepted records are CO, CO2, F2, H2O2, HNO, HOF, N2O and NH2F.
Further removals depend on your local QM9 connectivity groups. With so few
cases, treat this as an independent diagnostic only. Additional separately
curated organic data are needed for broad generalization claims.
