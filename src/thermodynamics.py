import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import PROCESSED, TABLES, FIGURES, make_dirs

R_CAL = 1.98720425864
# h*c/k_B in K cm; h*c*N_A in kcal/mol per inverse cm.
HC_OVER_K = 1.438776877
HCNA_KCAL = 0.00285914354

def geometry_type(xyz):
    if len(xyz) == 1:
        return "atomic"
    s = np.linalg.svd(xyz - xyz.mean(axis=0), compute_uv=False)
    return "linear" if s[1] <= max(s[0], 1e-12)*1e-4 else "nonlinear"

def harmonic_properties(freq, xyz, temperature=298.15):
    kind = geometry_type(xyz)
    expected = {"atomic": 0, "linear": 3*len(xyz)-5,
                "nonlinear": 3*len(xyz)-6}[kind]
    valid = len(freq) == expected and np.all(freq > 0)
    if not valid:
        return np.nan, np.nan, kind, expected, False
    zpve = 0.5 * HCNA_KCAL * freq.sum()
    x = HC_OVER_K * freq / temperature
    # Stable form of x^2 exp(x)/(exp(x)-1)^2.
    vib = R_CAL * np.sum(x*x*np.exp(-x)/(-np.expm1(-x))**2)
    rot = {"atomic": 0, "linear": R_CAL, "nonlinear": 1.5*R_CAL}[kind]
    cv = 1.5*R_CAL + rot + vib
    return zpve, cv, kind, expected, True

def main():
    make_dirs()
    df = pd.read_csv(PROCESSED / "molecules.csv")
    with np.load(PROCESSED / "structures.npz") as data:
        np.testing.assert_array_equal(df.qm9_id, data["ids"])
        z, xyz, frequencies = data["z"], data["xyz"], data["frequencies"]
    rows = []
    for i, molecule in enumerate(df.itertuples()):
        freq = frequencies[i][np.isfinite(frequencies[i])]
        zpve, cv, kind, expected, valid = harmonic_properties(freq, xyz[i][z[i]>0])
        rows.append((molecule.qm9_id, kind, expected, len(freq), valid, zpve, cv))
    out = pd.DataFrame(rows, columns=["qm9_id","geometry_type","expected_modes",
        "observed_modes","valid_modes","zpve_harmonic_kcal_mol","cv_rrho_cal_mol_K"])
    for reference, calc in [("zpve_kcal_mol","zpve_harmonic_kcal_mol"),
                            ("cv_cal_mol_K","cv_rrho_cal_mol_K")]:
        out[reference] = df[reference]
        out[f"{reference}_residual"] = out[calc] - out[reference]
    out.to_csv(TABLES / "thermodynamic_checks.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, ref, calc in zip(axes, ["zpve_kcal_mol","cv_cal_mol_K"],
                ["zpve_harmonic_kcal_mol","cv_rrho_cal_mol_K"]):
        sub = out[[ref, calc]].dropna()
        if not sub.empty:
            ax.scatter(sub[ref], sub[calc], s=2, alpha=.15)
            lo, hi = sub.min().min(), sub.max().max()
            ax.plot([lo,hi],[lo,hi],"k--")
        ax.set(xlabel=f"QM9 {ref}", ylabel=f"Reconstructed {calc}")
    fig.tight_layout()
    fig.savefig(FIGURES / "thermodynamic_validation.png", dpi=180)
    plt.close(fig)
    print(out.filter(like="_residual").describe())
    print("Invalid mode sets:", (~out.valid_modes).sum())

if __name__ == "__main__":
    main()
