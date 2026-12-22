"""Regenerate reference calculations, one named molecule per invocation."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import pyscf
from pyscf import gto,dft
from pyscf.hessian.thermo import harmonic_analysis

seeds={
'F2':('FF','F 0 0 0; F 1.41 0 0'),
'CO':('[C-]#[O+]','C 0 0 0; O 1.13 0 0'),
'HOF':('OF','O 0 0 0; H -.13 .96 0; F 1.44 0 0'),
'HNO':('N=O','N 0 0 0; O 1.21 0 0; H -.33 1 0'),
'OF2':('FOF','O 0 0 0; F 1.4 0 0; F -.32 1.36 0'),
'N2O':('N#[N+][O-]','N -1.13 0 0; N 0 0 0; O 1.18 0 0'),
'FNO':('FN=O','F -0.5 1.43 0; N 0 0 0; O 1.14 0 0'),
'NH2F':('NF','N 0 0 0; F 1.43 0 0; H -.32 .83 .49; H -.32 -.83 .49'),
'H2O2':('OO','O 0 0 0; O 1.46 0 0; H -.17 .95 0; H 1.63 -.43 .86'),
'NF3':('FN(F)F','N 0 0 0; F 1.24 0 .54; F -.62 1.074 .54; F -.62 -1.074 .54'),
'CO2':('O=C=O','C 0 0 0; O 1.16 0 0; O -1.16 0 0'),
'COF2':('O=C(F)F','C 0 0 0; O 1.17 0 0; F -.78 1.06 0; F -.78 -1.06 0'),
}

def calculate(name):
    smiles,atom=seeds[name]
    mol=gto.M(atom=atom,basis='6-31g(2df,p)',verbose=0,max_memory=750)
    def method():
        mf=dft.RKS(mol)
        mf.xc='B3LYPG'
        mf.grids.level=2
        mf.conv_tol=1e-10
        return mf
    def solve(mf,dm=None):
        mf.kernel(dm0=dm)
        if not mf.converged:
            raise RuntimeError('SCF failed')
        return mf
    scan=method().nuc_grad_method().as_scanner()
    def obj(x):
        mol.set_geom_(x.reshape(-1,3),unit='Bohr')
        energy,g=scan(mol)
        return energy,g.ravel()
    res=minimize(obj,mol.atom_coords().ravel(),jac=True,method='BFGS',options={'gtol':2e-5})
    if max(abs(res.jac))>2e-5:
        raise RuntimeError(res.message)
    mol.set_geom_(res.x.reshape(-1,3),unit='Bohr')
    mf=solve(method())
    h=mf.Hessian()
    freq=harmonic_analysis(mol,h.kernel(),imaginary_freq=False)['freq_wavenumber']
    if min(freq)<=0:
        raise RuntimeError(freq)
    r=mol.intor('int1e_r',comp=3)
    def mu(i,f):
        field=method()
        field.get_hcore=lambda *args: mf.get_hcore()+f*r[i]
        return solve(field,mf.make_rdm1()).dip_moment(unit='AU',verbose=0)[i]
    step=.0005
    alpha=[(mu(i,step)-mu(i,-step))/(2*step) for i in range(3)]
    occ=mol.nelectron//2
    record=dict(id=name,smiles=smiles,pyscf=pyscf.__version__,z=mol.atom_charges().tolist(),
        xyz=mol.atom_coords(unit='Angstrom').tolist(),frequencies=freq.tolist(),
        dipole_D=float(np.linalg.norm(mf.dip_moment(verbose=0))),energy_Ha=float(mf.e_tot),
        gap_Ha=float(mf.mo_energy[occ]-mf.mo_energy[occ-1]),alpha_diagonal=alpha,
        max_gradient=float(max(abs(res.jac))))
    print(record,flush=True)
    (Path(__file__).parent/'records'/f'{name}.json').write_text(json.dumps(record,indent=2))

if __name__=='__main__':
    calculate(sys.argv[1])
