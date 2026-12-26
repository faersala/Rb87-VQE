"""Offline reference calculation. No import path from VQE into this module."""
from functools import lru_cache
import numpy as np
from pyscf import fci, gto, scf, mcscf

TOL = 1e-8


def diagonalize(H):
    """Two electrons. Work in |p_alpha q_beta> and restrict to spin singlets."""
    m = H.active
    h = np.kron(H.h1, np.eye(m)) + np.kron(np.eye(m), H.h1)
    h += H.eri.transpose(0,2,1,3).reshape(m*m,m*m)
    h += np.eye(m*m)*H.core
    # Symmetric spatial wavefunctions. An antisymmetric spatial state is a triplet.
    i, j = np.triu_indices(m)
    sym = np.eye(m*m)[:, i*m+j] + np.eye(m*m)[:,j*m+i]
    sym /= np.linalg.norm(sym,axis=0)
    e, u = np.linalg.eigh(sym.T @ h @ sym)
    return float(e[0]), sym @ u[:, e-e[0] <= TOL], h


def validate_fci(H):
    # Independent PySCF full-CI implementation, before orbital updates.
    solver = fci.direct_spin0.FCI()
    solver.conv_tol = 1.e-12
    val, vec = solver.kernel(H.h1,H.eri,H.active,(1,1),ecore=H.core)
    energy, states, _ = diagonalize(H)
    if not solver.converged or abs(val-energy)>1.e-8 or (
            np.linalg.norm(states.T@vec.ravel())**2 < 1.-2.e-7):
        raise ArithmeticError("PySCF reference mismatch")
    return float(val)


def determinant_indices(m, mapping, compressed=False):
    if compressed:
        if m != 2:
            raise ValueError("binary index control for H2 only")
        return np.array([0,2,1,3])
    idx = np.array([(1<<i)+(1<<(m+j)) for i in range(m) for j in range(m)])
    if mapping == "parity":
        for i in range(2*m-1):
            idx ^= ((idx>>i)&1)<<(i+1)
    elif mapping != "jw":
        raise ValueError(mapping)
    return idx


@lru_cache(maxsize=4096)
def transitions(word):
    x = np.arange(1<<len(word))
    y = x.copy()
    weights = np.ones(len(x),complex)
    for i,ch in enumerate(word):
        if ch in 'XY':
            y ^= 1<<i
        if ch in 'ZY':
            weights *= 1-2*((x>>i)&1)
        if ch == 'Y':
            weights *= 1j
    return y, weights


def pauli_matrix(H):
    """Build directly from Pauli actions. Check JW including exchange signs."""
    dim = 1<<H.nqubits
    op = np.zeros((dim,dim),complex)
    x = np.arange(dim)
    for word, coefficient in H.terms.items():
        y, value = transitions(word)
        op[y,x] += coefficient*value
    return op


def negativity(rho):
    """Per-site negativity versus the rest. NPT certifies entanglement across that cut."""
    n = len(rho).bit_length()-1
    axes = rho.reshape([2]*2*n)
    return [float(-np.minimum(0,np.linalg.eigvalsh(
        axes.swapaxes(n-1-i,2*n-1-i).reshape(rho.shape))).sum()) for i in range(n)]


def analyze(H, hw, result, ideal=False, audit=True):
    # This evaluator is deliberately run *after* the finite-shot trajectory is complete.
    from .. import chemistry, physics
    rotated = chemistry.rotate(H, result["rotation"])
    e0, orbit, direct = diagonalize(rotated)
    if audit and abs(validate_fci(H)-e0)>1.e-8:
        raise ArithmeticError("orbital rotation changed FCI")
    gates = result["gates"]
    rho, retain, meta = physics.prepare(gates,hw,ideal=ideal)
    pure = physics.prepare(gates,hw,ideal=True)[0]
    compact = len(rho) == 4 and H.nqubits == 4
    ids = determinant_indices(H.active,H.mapping,compact)
    if compact:
        op = np.zeros_like(rho)
        op[np.ix_(ids,ids)] = direct
    else:
        op = pauli_matrix(rotated)
        if not np.allclose(op[np.ix_(ids,ids)],direct,atol=2e-9,rtol=0):
            raise ArithmeticError("Pauli sector and determinant basis disagree")
    for r in (pure,rho):
        if not (abs(np.trace(r)-1)<1e-8 and np.max(abs(r-r.conj().T))<1e-8
                and np.linalg.eigvalsh(r).min()>=-1e-8):
            raise ArithmeticError("invalid state")
    projected = rho[np.ix_(ids,ids)]
    fcond = float(np.trace(orbit.T@projected@orbit).real)
    fideal = float(np.trace(orbit.T@pure[np.ix_(ids,ids)]@orbit).real)
    reached = 1. if ideal else (1-(1-hw['declared'])**16)*hw['ready']/hw['declared']
    def expectation(r):
        return float(np.einsum("ij,ji",op,r).real)
    energy = result['energy']
    if energy is not None and not np.isfinite(energy):
        raise ValueError("nonfinite reported energy")
    delta = None if energy is None else 1000*abs(energy-e0)
    true_f = fcond * reached * retain
    neg = negativity(rho)
    return dict(fci=e0,hf=H.hf,core=H.core,nuclear=H.nuclear,degenerate=orbit.shape[1],
                final_terms=len(rotated.terms),full_groups=len(rotated.groups),
                abs_mha=delta,fidelity=true_f,conditional=fcond,ideal_fidelity=fideal,
                correct_launch=reached,survival=retain,ceiling=reached*retain,
                sector=float(np.trace(projected).real),negative_cuts=neg,
                entangled=sum(v>1e-9 for v in neg),gate_meta=meta,
                ideal_at_theta=expectation(pure),noisy_at_theta=expectation(rho),
                joint=bool(delta is not None and delta<=1.6 and true_f>=.99))


def casci_check(name, r, basis="sto-3g"):
    """Independent AO build using PySCF CASCI, not the solver's frozen integrals."""
    atom = "Li" if name=="LiH" else "H"
    mol = gto.M(atom=f"{atom} 0 0 0; H 0 0 {r}",basis=basis,unit="Angstrom",
                verbose=0,spin=0,symmetry="C2v")
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.kernel()
    if not mf.converged or (name=="LiH" and r>4.5):
        # At dissociation a converged ionic RHF stationary point can have
        # negative excitation gaps. Seed Newton from a damped SCF as a check.
        roots = [mf]
        for shift in (.25,.65):
            seed = scf.RHF(mol)
            seed.level_shift = shift
            seed.max_cycle = 28
            seed.kernel()
            root = scf.RHF(mol).newton()
            root.conv_tol = 1.e-11
            root.kernel(seed.mo_coeff,seed.mo_occ)
            roots.append(root)
        mf = min((m for m in roots if m.converged), key=lambda w:w.e_tot)
    if not mf.converged:
        raise RuntimeError("independent SCF failure")
    from pyscf import symm
    labels = symm.label_orb_symm(mol,mol.irrep_name,mol.symm_orb,mf.mo_coeff)
    def run(active, ne):
        calc = mcscf.CASCI(mf,len(active),ne)
        calc.fcisolver = fci.direct_spin0.FCI(mol)
        calc.fcisolver.conv_tol = 1e-11
        mo = calc.sort_mo(active,base=0)
        return float(calc.kernel(mo)[0])
    core = int(name=="LiH")
    sigma = [i for i in range(core,len(labels)) if labels[i]=="A1"]
    allval = list(range(core,len(labels)))
    d = dict(hf=float(mf.e_tot),frozen_all=run(allval,2),n=len(allval))
    if basis=="sto-3g":
        d.update(sigma=run(sigma,2),all_electron=run(list(range(len(labels))),mol.nelectron))
    return d
