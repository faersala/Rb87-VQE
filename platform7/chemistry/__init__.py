"""RHF, explicit frozen-core reduction, Pauli mapping and measurement groups.

Public distances are in angstroms, energies in Hartree. No VQE state,
reference vector or correlated energy is computed in this package.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from pyscf import ao2mo, gto, scf, symm

from .pauli import group, transform


@dataclass(frozen=True)
class Integrals:
    molecule: str
    distance: float
    basis: str
    active: int
    nqubits: int
    ncore: int
    orbitals: str
    active_indices: tuple
    h1: np.ndarray
    eri: np.ndarray
    core: float
    nuclear: float
    hf: float
    mp2: np.ndarray
    rotation: np.ndarray
    mo_coeff: np.ndarray
    orbital_energies: np.ndarray


@dataclass(frozen=True)
class Hamiltonian(Integrals):
    mapping: str
    terms: dict
    groups: dict


def _orient(c):
    """Fix irrelevant orbital signs deterministically for compiler reproducibility."""
    peak = c[np.argmax(abs(c),axis=0),np.arange(c.shape[1])]
    return c * np.sign(peak)


@lru_cache(maxsize=256)
def _canonical(molecule, distance, basis, active):
    if molecule not in ("H2","LiH") or not 0 < distance < np.inf:
        raise ValueError("H2 or LiH with finite positive separation required")
    ncore = int(molecule == "LiH")
    mol = gto.M(atom=[("Li" if ncore else "H", (0,0,0)), ("H",(0,0,distance))],
                unit="Angstrom", basis=basis, spin=0, charge=0, symmetry="C2v", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1.e-11
    mf.max_cycle = 80
    mf.kernel()
    if not mf.converged or (ncore and distance > 4.5):
        # At large R closed-shell SCF can cycle. Try the symmetry-preserving
        # Newton optimizer after level shifting and compare converged RHF roots.
        candidates = [mf] if mf.converged else []
        for shift in (.3,.8):
            trial = scf.RHF(mol)
            trial.max_cycle, trial.level_shift = 24,shift
            trial.kernel()
            rescue = scf.RHF(mol).newton()
            rescue.conv_tol = 1.e-11
            rescue.kernel(trial.mo_coeff,trial.mo_occ)
            if rescue.converged:
                candidates.append(rescue)
        if not candidates:
            raise RuntimeError(f"RHF failed at {distance} angstrom")
        mf = min(candidates,key=lambda obj:obj.e_tot)
    labels = symm.label_orb_symm(mol,mol.irrep_name,mol.symm_orb,mf.mo_coeff)
    occ = list(np.flatnonzero(mf.mo_occ == 2))
    virt = list(np.flatnonzero(mf.mo_occ == 0))
    if len(occ) != ncore+1 or any(labels[i] != "A1" for i in occ):
        raise RuntimeError("unexpected RHF occupation")
    # Select sigma-like A1 functions first, then the other irreps by energy.
    selected = occ[ncore:] + sorted(virt,key=lambda i:(labels[i]!="A1",mf.mo_energy[i]))
    m = (2+ncore if active is None else len(selected) if active == "all" else active)
    if type(m) is not int or not 2 <= m <= len(selected):
        raise ValueError("active must be a valid spatial count or 'all'")
    ids = selected[:m]
    c = _orient(mf.mo_coeff[:,ids])
    frozen = mf.mo_coeff[:,occ[:ncore]]
    d = 2*frozen @ frozen.T
    h = mf.get_hcore()
    v = mf.get_veff(mol,d)
    core = mol.energy_nuc() + np.sum(d*(h+.5*v))
    h1 = c.T @ (h+v) @ c
    eri = ao2mo.kernel(mol,c,compact=False).reshape((m,)*4)
    if abs(core+2*h1[0,0]+eri[0,0,0,0]-mf.e_tot) > 1.e-8:
        raise ArithmeticError("frozen core failed closed-shell energy check")
    energies = np.asarray(mf.mo_energy[ids])
    denom = 2*energies[0] - energies[1:,None] - energies[None,1:]
    if np.min(abs(denom)) < 1.e-10:
        raise ArithmeticError("unresolved perturbative denominator")
    t = eri[0,1:,0,1:]/denom
    return Integrals(molecule,float(distance),basis,m,2*m,ncore,"canonical",tuple(map(int,ids)),
                     h1,eri,float(core),float(mol.energy_nuc()),float(mf.e_tot),
                     .5*(t+t.T),np.eye(m),c,energies)


def _rotated(data, r):
    if np.iscomplexobj(r):
        raise ValueError("real orthogonal rotation required")
    r = np.asarray(r,dtype=float)
    if r.shape != (data.active,)*2 or not np.allclose(r.T@r,np.eye(data.active),atol=1e-9,rtol=0):
        raise ValueError("wrong size or non-orthogonal rotation")
    eri = np.einsum("ijkl,ip,jq,kr,ls->pqrs",data.eri,r,r,r,r,optimize=True)
    return replace(data,h1=r.T @ data.h1 @ r,eri=eri,mo_coeff=data.mo_coeff @ r,
                   rotation=data.rotation @ r)


def integrals(molecule, distance, *, basis="sto-3g", active=None, orbitals="canonical"):
    """Active h1 and (pq|rs), including nuclear repulsion in core exactly once."""
    data = _canonical(molecule,distance,basis,active)
    if orbitals == "canonical":
        return data
    if orbitals != "mp2":
        raise ValueError("orbitals must be canonical or mp2")
    values, vectors = np.linalg.eigh(data.mp2)
    r = np.eye(data.active)
    r[1:,1:] = _orient(vectors[:,np.argsort(-abs(values))])
    return replace(_rotated(data,r),orbitals=orbitals,mp2=r[1:,1:].T@data.mp2@r[1:,1:])


def build(molecule, distance, *, basis="sto-3g", active=None, mapping="jw", orbitals="canonical"):
    data = integrals(molecule,distance,basis=basis,active=active,orbitals=orbitals)
    terms = transform(data.h1,data.eri,data.core,mapping)
    return Hamiltonian(**vars(data),mapping=mapping,terms=terms,groups=group(terms))


def rotate(hamiltonian, rotation):
    """Rotate active orbitals only. hf and mp2 are the original initialization data."""
    out = _rotated(hamiltonian,rotation)
    terms = transform(out.h1,out.eri,out.core,out.mapping)
    return replace(out,terms=terms,groups=group(terms))
