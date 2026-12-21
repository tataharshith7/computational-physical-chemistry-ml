import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .config import PROCESSED, TABLES, FIGURES, TARGETS, ISOMER_FORMULA, make_dirs

def main():
    make_dirs()
    df = pd.read_csv(PROCESSED / "molecules.csv")
    cols = list(TARGETS)
    df[cols].describe().T.to_csv(TABLES / "property_summary.csv")
    df.isna().sum().rename("missing").to_csv(TABLES / "missing_values.csv")
    df.formula.value_counts().rename("count").to_csv(TABLES / "formula_counts.csv")
    ax = df.n_heavy.value_counts().sort_index().plot.bar(color="steelblue")
    ax.set(xlabel="Number of heavy atoms", ylabel="Molecule count")
    ax.figure.tight_layout()
    ax.figure.savefig(FIGURES / "molecular_sizes.png", dpi=180)
    plt.close(ax.figure)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (target, unit) in zip(axes.flat, TARGETS.items()):
        ax.hist(df[target], bins=70, color="steelblue")
        ax.set(xlabel=f"{target} [{unit}]", ylabel="Count")
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "property_distributions.png", dpi=180)
    plt.close(fig)
    iso = df[df.formula == ISOMER_FORMULA]
    iso.to_csv(TABLES / "isomer_metadata.csv", index=False)
    if len(iso):
        iso[cols].describe().T.to_csv(TABLES / "isomer_property_summary.csv")
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, target in zip(axes, cols[:3]):
            ax.hist(iso[target], bins=40, color="darkorange")
            ax.set(xlabel=f"{target} [{TARGETS[target]}]", ylabel="Count")
        fig.tight_layout()
        fig.savefig(FIGURES / "isomer_distributions.png", dpi=180)
        plt.close(fig)
    print(f"{len(df):,} retained molecules, {len(iso):,} {ISOMER_FORMULA} records")

if __name__ == "__main__":
    main()
