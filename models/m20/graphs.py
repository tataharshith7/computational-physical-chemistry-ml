"""Packed graphs with zero padding and no fitted vocabulary."""
import numpy as np
import pandas as pd
from rdkit import Chem

ELEMENTS = (1, 6, 7, 8, 9)
WIDTH = 12


def encode(smiles):
    if not isinstance(smiles, str) or not smiles or any(c.isspace() for c in smiles):
        raise ValueError("Missing SMILES or whitespace")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("RDKit could not sanitize molecule")
    n = mol.GetNumAtoms()
    nodes = np.zeros((n, WIDTH), np.float32)
    for i, atom in enumerate(mol.GetAtoms()):
        nodes[i, ELEMENTS.index(atom.GetAtomicNum())] = 1
        nodes[i, 5:] = (atom.GetTotalNumHs()/4, atom.GetDegree()/4,
                        atom.GetFormalCharge(), atom.GetIsAromatic(), atom.IsInRing(),
                        atom.GetHybridization() == Chem.HybridizationType.SP,
                        atom.GetHybridization() == Chem.HybridizationType.SP2)
    adj = np.eye(n, dtype=np.float32)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adj[i, j] = adj[j, i] = bond.GetBondTypeAsDouble()
    inv = 1 / np.sqrt(adj.sum(1))
    return nodes, adj * inv[:, None] * inv[None, :]


def build(series, report):
    # QM9 has at most nine heavy atoms. Grow for larger external structures.
    capacity = 9
    packed = np.zeros((len(series), capacity, WIDTH+capacity), np.float32)
    errors = []
    for i, (key, smiles) in enumerate(series.items()):
        try:
            nodes, adj = encode(smiles)
        except (ValueError, RuntimeError, OverflowError) as exc:
            errors.append((key, smiles, str(exc)))
            continue
        n = len(nodes)
        if n > capacity:
            delta = n-capacity
            packed = np.pad(packed, ((0,0),(0,delta),(0,delta)))
            capacity = n
        packed[i, :n, :WIDTH] = nodes
        packed[i, :n, WIDTH:WIDTH+n] = adj
    pd.DataFrame(errors, columns=['id','smiles','reason']).to_csv(report, index=False)
    if errors:
        raise ValueError(f'{len(errors)} invalid graphs, see {report}')
    return packed
