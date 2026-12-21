import argparse
from collections import Counter
import re
import tarfile

import numpy as np
import pandas as pd

from .config import (
    ARCHIVE,
    EXCLUDED,
    PROCESSED,
    MAX_ATOMS,
    MAX_MODES,
    ELEMENTS,
    ATOMIC_NUMBERS,
    HARTREE_TO_KCAL,
    HARTREE_TO_EV,
    make_dirs
)


PROPERTY_NAMES = (
    "A_GHz",
    "B_GHz",
    "C_GHz",
    "dipole_D",
    "polarizability_bohr3",
    "homo_Ha",
    "lumo_Ha",
    "gap_Ha",
    "r2_bohr2",
    "zpve_Ha",
    "U0_Ha",
    "U_Ha",
    "enthalpy_Ha",
    "free_energy_Ha",
    "cv_cal_mol_K"
)


def number(text):
    return float(text.replace("*^", "e"))


def formula(counts):
    return "".join(
        e + (str(counts[e]) if counts[e] > 1 else "")
        for e in ELEMENTS
        if counts[e]
    )


def read_exclusions(path):

    indices = set()

    for line in path.read_text().splitlines():

        match = re.match(r"^\s*(\d+)\s+", line)

        if match:
            indices.add(int(match.group(1)))

    if len(indices) != 3054 or not all(
        1 <= i <= 133885 for i in indices
    ):
        raise ValueError(
            f"Expected 3054 QM9 exclusions; got {len(indices)}"
        )

    return indices


def parse_xyz(text):

    lines = text.splitlines()

    n = int(lines[0])

    fields = lines[1].split()

    if (
        len(fields) != 17
        or fields[0] not in ("gdb", "gdb9")
        or not 1 <= n <= MAX_ATOMS
    ):
        raise ValueError("Invalid QM9 XYZ header")

    record = dict(
        zip(PROPERTY_NAMES, map(number, fields[2:]))
    )

    record["qm9_id"] = int(fields[1])

    atoms = [
        line.split()
        for line in lines[2:2 + n]
    ]

    symbols = [a[0] for a in atoms]

    z = np.array(
        [ATOMIC_NUMBERS[s] for s in symbols],
        dtype=np.int16
    )

    xyz = np.array(
        [
            [number(v) for v in a[1:4]]
            for a in atoms
        ]
    )

    frequencies = np.array(
        [number(v) for v in lines[2 + n].split()],
        dtype=float
    )

    smiles = lines[3 + n].split()

    record["smiles_original"] = smiles[0]
    record["smiles_relaxed"] = smiles[1]

    counts = Counter(symbols)

    record.update(
        {f"n_{e}": counts[e] for e in ELEMENTS}
    )

    record["formula"] = formula(counts)

    record["n_atoms"] = n

    record["n_heavy"] = n - counts["H"]

    record["n_frequencies"] = len(frequencies)

    record["zpve_kcal_mol"] = (
        record["zpve_Ha"] * HARTREE_TO_KCAL
    )

    record["gap_eV"] = (
        record["gap_Ha"] * HARTREE_TO_EV
    )

    if not (
        np.isfinite(
            [record[k] for k in PROPERTY_NAMES]
        ).all()
        and np.isfinite(xyz).all()
        and np.isfinite(frequencies).all()
    ):
        raise ValueError(
            f"Nonfinite QM9 values: ID={record['qm9_id']}"
        )

    if len(frequencies) > max(0, 3 * n - 5):

        print(
            f"Unexpected frequency count: "
            f"QM9 ID={record['qm9_id']}, "
            f"atoms={n}, "
            f"frequencies={len(frequencies)}",
            flush=True
        )

    return record, z, xyz, frequencies


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        help="Small smoke-test subset only"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    make_dirs()

    excluded = read_exclusions(EXCLUDED)

    rows = []
    zs = []
    geometries = []
    freq_rows = []

    skipped = 0

    print("Starting QM9 data preparation...")

    with tarfile.open(ARCHIVE, "r|bz2") as archive:

        for member in archive:

            if (
                not member.isfile()
                or not member.name.endswith(".xyz")
            ):
                continue

            with archive.extractfile(member) as f:
                text = f.read().decode()

            qm9_id = int(
                text.splitlines()[1].split()[1]
            )

            if qm9_id in excluded:

                skipped += 1
                continue

            record, z, xyz, frequencies = parse_xyz(text)

            rows.append(record)

            zs.append(
                np.pad(
                    z,
                    (0, MAX_ATOMS - len(z))
                )
            )

            geometries.append(
                np.pad(
                    xyz,
                    (
                        (0, MAX_ATOMS - len(z)),
                        (0, 0)
                    )
                )
            )

            freq_rows.append(frequencies)

            if len(rows) % 10000 == 0:

                print(
                    f"Parsed {len(rows):,} molecules; "
                    f"{skipped:,} excluded",
                    flush=True
                )

            if args.limit and len(rows) == args.limit:
                break

    df = pd.DataFrame(rows)

    if df.empty or df.qm9_id.duplicated().any():

        raise ValueError(
            "Empty dataset or duplicate molecule IDs"
        )

    if args.limit is None and (
        len(df) != 130831 or skipped != 3054
    ):

        raise ValueError(
            f"Unexpected full dataset: "
            f"{len(df)} kept, "
            f"{skipped} excluded"
        )

    order = np.argsort(df.qm9_id.to_numpy())

    max_modes = max(
        MAX_MODES,
        max(len(freq) for freq in freq_rows)
    )

    frequency_matrix = np.full(
        (len(freq_rows), max_modes),
        np.nan,
        dtype=float
    )

    for i, freq in enumerate(freq_rows):

        frequency_matrix[i, :len(freq)] = freq

    print("Saving processed molecular properties...")

    df.iloc[order].to_csv(
        PROCESSED / "molecules.csv",
        index=False
    )

    print("Saving molecular structures...")

    np.savez_compressed(
        PROCESSED / "structures.npz",
        ids=df.qm9_id.to_numpy()[order],
        z=np.asarray(zs)[order],
        xyz=np.asarray(geometries)[order],
        frequencies=frequency_matrix[order]
    )

    print("\nData preparation completed.")

    print(f"Retained molecules: {len(df):,}")

    print(f"Excluded molecules: {skipped:,}")

    print(
        f"Maximum observed frequency count: "
        f"{max(len(freq) for freq in freq_rows)}"
    )

    print(f"Frequency array width: {max_modes}")

    print(f"Output directory: {PROCESSED}")


if __name__ == "__main__":
    main()