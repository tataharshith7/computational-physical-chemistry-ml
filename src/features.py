import numpy as np
import pandas as pd
from .config import (PROCESSED, TABLES, ELEMENTS, MAX_ATOMS, make_dirs)

def coulomb_spectrum(z, xyz):
    """Z_i Z_j / r_ij (distance in angstrom), diagonal 0.5 Z_i^2.4."""
    z = np.asarray(z, dtype=float)
    delta = xyz[:, None, :] - xyz[None, :, :]
    distances = np.linalg.norm(delta, axis=2)
    offdiag = ~np.eye(len(z), dtype=bool)
    if np.any(distances[offdiag] <= 1e-8):
        raise ValueError("Coincident atoms")
    matrix = np.zeros_like(distances)
    matrix[offdiag] = (z[:, None]*z[None, :])[offdiag]/distances[offdiag]
    np.fill_diagonal(matrix, 0.5*z**2.4)
    values = np.linalg.eigvalsh(matrix)
    values = values[np.argsort(-np.abs(values), kind="stable")]
    return np.pad(values, (0, MAX_ATOMS-len(values)))

def physics_features(z, xyz):
    centered = xyz - xyz.mean(axis=0)
    radius = np.sqrt(np.mean(np.sum(centered**2, axis=1)))
    dist = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    pairs = dist[np.triu_indices(len(z), 1)]
    distance_stats = [pairs.mean(), pairs.std(), pairs.min(), pairs.max()] if len(pairs) else [0]*4
    return np.r_[coulomb_spectrum(z, xyz), radius, distance_stats]

def chemistry_features(smiles, counts, generator, patterns):
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors, Lipinski
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("Invalid relaxed SMILES")
    with_h = Chem.AddHs(molecule)
    observed = [sum(a.GetSymbol() == e for a in with_h.GetAtoms()) for e in ELEMENTS]
    if observed != list(counts):
        raise ValueError("SMILES and XYZ composition mismatch")
    group = Chem.MolToSmiles(molecule, isomericSmiles=False)
    descriptors = [
        Descriptors.MolWt(molecule), Descriptors.TPSA(molecule),
        Lipinski.NumHDonors(molecule), Lipinski.NumHAcceptors(molecule),
        rdMolDescriptors.CalcNumRings(molecule),
        rdMolDescriptors.CalcNumAromaticRings(molecule),
        rdMolDescriptors.CalcNumRotatableBonds(molecule),
        rdMolDescriptors.CalcFractionCSP3(molecule),
        sum(b.GetBondType() == Chem.BondType.DOUBLE for b in molecule.GetBonds()),
        sum(b.GetBondType() == Chem.BondType.TRIPLE for b in molecule.GetBonds()),
        *[len(molecule.GetSubstructMatches(pattern)) for pattern in patterns],
    ]
    fingerprint = generator.GetFingerprintAsNumPy(molecule)
    return np.r_[descriptors, fingerprint], group

def main():
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    make_dirs()
    df = pd.read_csv(PROCESSED / "molecules.csv")
    with np.load(PROCESSED / "structures.npz") as data:
        np.testing.assert_array_equal(df.qm9_id, data["ids"])
        z, xyz = data["z"], data["xyz"]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    patterns = [Chem.MolFromSmarts(s) for s in [
        "[CX3]=[OX1]", "[OX2H]", "[OD2]([#6])[#6]", "[NX3;!$(N-C=O)]"
    ]]
    counts = df[[f"n_{e}" for e in ELEMENTS]].to_numpy()
    keep, chem, phys, groups, failures = [], [], [], [], []
    for i, row in enumerate(df.itertuples()):
        try:
            c, group = chemistry_features(row.smiles_relaxed, counts[i], generator, patterns)
            p = physics_features(z[i][z[i]>0], xyz[i][z[i]>0])
            if not (np.isfinite(c).all() and np.isfinite(p).all()):
                raise ValueError("Nonfinite feature")
        except ValueError as error:
            failures.append((row.qm9_id, str(error)))
            continue
        keep.append(i)
        chem.append(c)
        phys.append(p)
        groups.append(group)
        if len(keep) % 10000 == 0:
            print(f"Generated features for {len(keep):,} molecules", flush=True)
    pd.DataFrame(failures, columns=["qm9_id","reason"]).to_csv(
        TABLES / "feature_failures.csv", index=False)
    if not keep:
        raise ValueError("No valid molecular descriptors")
    np.savez_compressed(PROCESSED / "features.npz",
        ids=df.qm9_id.to_numpy()[keep], groups=np.asarray(groups),
        composition=counts[keep].astype(np.float32),
        chemistry=np.asarray(chem, dtype=np.float32),
        physics=np.asarray(phys, dtype=np.float32))
    print(f"Features: {len(keep):,} retained, {len(failures):,} failed.")

if __name__ == "__main__":
    main()
