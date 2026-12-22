"""Build one immutable, locally screened external transfer panel."""
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdFingerprintGenerator
from .config import ROOT, PROCESSED, TABLES, MAX_ATOMS, ELEMENTS, HARTREE_TO_EV
from .features import chemistry_features, physics_features
from .thermodynamics import harmonic_properties
from models.benchmark import digest, id_hash, write_json
import compare_models as spec

SOURCE=ROOT/'external_source'
BLOCKS=('composition','chemistry','physics')


def make_panel(dest, excluded):
    generator=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=512)
    patterns=[Chem.MolFromSmarts(s) for s in (
        '[CX3]=[OX1]','[OX2H]','[OD2]([#6])[#6]','[NX3;!$(N-C=O)]')]
    rows,blocks,structures,removed=[],[],[],[]
    periodic=Chem.GetPeriodicTable()
    for path in sorted((SOURCE/'records').glob('*.json')):
        rec=json.loads(path.read_text())
        z=np.array(rec['z'],int)
        xyz=np.array(rec['xyz'],float)
        freq=np.array(rec['frequencies'],float)
        counts=[int(sum(z==periodic.GetAtomicNumber(e))) for e in ELEMENTS]
        c,group=chemistry_features(rec['smiles'],counts,generator,patterns)
        if group in excluded:
            removed.append(rec['id'])
            continue
        p=physics_features(z,xyz)
        zpve,cv,_,_,valid=harmonic_properties(freq,xyz)
        if not valid or rec['max_gradient']>2e-5 or min(rec['alpha_diagonal'])<=0:
            raise ValueError(path)
        rows.append(dict(id=rec['id'],group=group,smiles=rec['smiles'],
            zpve_kcal_mol=zpve,cv_cal_mol_K=cv,dipole_D=rec['dipole_D'],
            gap_eV=rec['gap_Ha']*HARTREE_TO_EV,
            polarizability_bohr3=np.mean(rec['alpha_diagonal'])))
        blocks.append((counts,c,p))
        structures.append((z,xyz,freq))
    if len(rows)<2:
        raise ValueError('Insufficient independent molecules')
    df=pd.DataFrame(rows)
    if df.group.duplicated().any() or not np.isfinite(df[list(spec.units)]).all().all():
        raise ValueError('Duplicate group or invalid targets')
    ids=np.asarray(df.id.tolist())
    arrays={k:np.asarray(v,dtype=np.float32) for k,v in zip(BLOCKS,zip(*blocks))}
    X=np.column_stack(list(arrays.values()))
    if X.shape!=(len(df),565) or not np.isfinite(X).all():
        raise ValueError('Bad descriptors')
    df.to_csv(dest/'molecules.csv',index=False)
    np.savez_compressed(dest/'features.npz',ids=ids,groups=np.asarray(df.group.tolist()),**arrays)
    atoms=np.zeros((len(df),MAX_ATOMS),int)
    coordinates=np.zeros((len(df),MAX_ATOMS,3))
    modes=np.full((len(df),3*MAX_ATOMS-5),np.nan)
    for i,(z,xyz,freq) in enumerate(structures):
        atoms[i,:len(z)]=z
        coordinates[i,:len(z)]=xyz
        modes[i,:len(freq)]=freq
    np.savez_compressed(dest/'structures.npz',ids=ids,z=atoms,xyz=coordinates,frequencies=modes)
    return df,removed


def main():
    split=TABLES/'splits_grouped.csv'
    reference=PROCESSED/'features.npz'
    groups=pd.read_csv(split,dtype=str,keep_default_na=False)['group']
    with np.load(reference,allow_pickle=False) as f:
        if set(f['groups'])!=set(groups) or len(f['ids'])!=len(groups) or '' in set(groups):
            raise ValueError('Check local QM9 groups and splits')
        if [f[k].shape[1] for k in BLOCKS]!=[5,526,34]:
            raise ValueError('Unexpected QM9 feature layout')
    sources=json.loads((SOURCE/'hashes.json').read_text())
    if {p.name:digest(p) for p in (SOURCE/'records').glob('*.json')}!=sources:
        raise ValueError('Reference calculations changed')
    out=PROCESSED/'external'
    if out.exists() and not any(out.iterdir()):
        out.rmdir()
    with tempfile.TemporaryDirectory(dir=PROCESSED) as tmp:
        stage=Path(tmp)/'panel'
        stage.mkdir()
        df,removed=make_panel(stage,set(groups))
        dataset='SmallMoleculeTransfer-v1'
        audit=dict(dataset=dataset,units=spec.units,labels_verified=True,features_verified=True,
            freeze_scope='per_model',method='PySCF B3LYPG/6-31G(2df,p)',temperature_K=298.15,
            reference_hashes=sources,split_sha256=digest(split),rdkit=rdBase.rdkitVersion,
            excluded_overlap=removed,count=len(df),eval_hash=id_hash(df.id.tolist(),dataset),
            files={p.name:digest(p) for p in stage.iterdir()})
        write_json(stage/'audit.json',audit)
        if out.exists():
            for p in stage.iterdir():
                if not (out/p.name).is_file() or digest(out/p.name)!=digest(p):
                    raise FileExistsError(f'Existing external data differs at {p.name}. No overwrite.')
        else:
            stage.rename(out)
    report=TABLES.parent/'external'
    report.mkdir(exist_ok=True)
    write_json(report/'audit.json',audit,frozen=True)
    print('Retained',len(df),'Excluded for overlap',removed,'Evaluation hash',audit['eval_hash'])

if __name__=='__main__':
    main()
