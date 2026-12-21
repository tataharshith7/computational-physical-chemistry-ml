from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
FIGURES = ROOT / "results/figures"
TABLES = ROOT / "results/tables"
ARCHIVE = RAW / "dsgdb9nsd.xyz.tar.bz2"
EXCLUDED = RAW / "uncharacterized.txt"
ELEMENTS = ("C", "H", "F", "N", "O")
ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
MAX_ATOMS = 29
MAX_MODES = 3 * MAX_ATOMS
SEED = 42
TARGETS = {
    "zpve_kcal_mol": "kcal/mol",
    "cv_cal_mol_K": "cal/(mol K)",
    "dipole_D": "D",
    "gap_eV": "eV",
    "polarizability_bohr3": "bohr^3",
}
ISOMER_FORMULA = "C7H10O2"
HARTREE_TO_KCAL = 627.509474
HARTREE_TO_EV = 27.211386246

def make_dirs():
    for path in (RAW, PROCESSED, FIGURES, TABLES):
        path.mkdir(parents=True, exist_ok=True)
