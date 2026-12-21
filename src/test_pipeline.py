import unittest
import numpy as np
from src.prepare_data import parse_xyz, formula
from src.thermodynamics import harmonic_properties, R_CAL, HCNA_KCAL
from src.features import coulomb_spectrum
from src.train_baselines import split_data

WATER = """3
gdb 1 1 2 3 1.8 6 -0.2 0.1 0.3 12 0.02 -76 -75.9 -75.8 -75.7 6
O 0 0 0 0
H 0.95 0 0 0
H -0.24 0.92 0 0
1600 3700 3800
O O
InChI=1S/H2O/h1H2 InChI=1S/H2O/h1H2
"""

class TestPipeline(unittest.TestCase):
    def test_parse(self):
        row, z, xyz, freq = parse_xyz(WATER)
        self.assertEqual(row["formula"], "H2O")
        self.assertEqual(row["qm9_id"], 1)
        self.assertEqual(row["dipole_D"], 1.8)
        self.assertEqual(row["cv_cal_mol_K"], 6)
        self.assertEqual(formula({"C":7,"H":10,"O":2,"N":0,"F":0}), "C7H10O2")
        np.testing.assert_array_equal(z, [8,1,1])
        self.assertEqual(xyz.shape, (3,3))
        self.assertEqual(len(freq),3)
    def test_rrho(self):
        _, _, xyz, freq = parse_xyz(WATER)
        zpve, cv, kind, expected, valid = harmonic_properties(freq,xyz)
        self.assertTrue(valid)
        self.assertEqual(kind,"nonlinear")
        self.assertEqual(expected,3)
        self.assertAlmostEqual(zpve, .5 * HCNA_KCAL * freq.sum())
        self.assertGreater(cv,3*R_CAL)
        self.assertLess(cv,6*R_CAL)
        self.assertFalse(harmonic_properties(freq[:2],xyz)[-1])
    def test_coulomb_invariance(self):
        _, z, xyz, _ = parse_xyz(WATER)
        order = [2,0,1]
        vec = coulomb_spectrum(z,xyz)
        np.testing.assert_allclose(vec,coulomb_spectrum(z[order],xyz[order]+7),atol=1e-10)
        np.testing.assert_allclose(vec,coulomb_spectrum(z,xyz[:,[1,0,2]]),atol=1e-10)
    def test_split(self):
        groups = np.repeat(np.arange(40).astype(str),2)
        formulas = np.array(["C7H10O2"]*8+["other"]*72)
        for mode in ["grouped","formula_holdout"]:
            train,val,test = split_data(groups,formulas,mode)
            self.assertEqual(len(set(train)|set(val)|set(test)),len(groups))
            if mode == "formula_holdout":
                self.assertTrue(np.all(formulas[test]=="C7H10O2"))
                self.assertTrue(np.all(formulas[train]!="C7H10O2"))

if __name__ == "__main__":
    unittest.main()
