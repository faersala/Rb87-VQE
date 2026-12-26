"""Native real circuits for a two-electron singlet sector. No Hamiltonian solve."""
from math import pi
import numpy as np


def _cx(i,j):
    return [("ry",j,-pi/2), ("cz",i,j), ("ry",j,pi/2)]


def _one_hot(start, angles):
    # At step j, split only the component that has not moved off orbital zero.
    # Ry(t) Z Ry(-t) |0> = Ry(2t)|0>.  A following CNOT vacates orbital zero.
    gates = [("ry",start,pi), ("ry",start+1,2*angles[0]), *_cx(start+1,start)]
    for offset, t in enumerate(angles[1:],2):
        j = start+offset
        gates.extend([("ry",j,-t),("cz",start,j),("ry",j,t),*_cx(j,start)])
    return gates


def _givens(i,t):
    # Conjugate controlled Ry by CNOT, rotating |10>,|01> and preserving 00,11.
    j = i+1
    return [*_cx(i,j),("ry",i,t),*_cx(j,i),("ry",i,-t),*_cx(j,i),*_cx(i,j)]


def initial(H, ansatz):
    m = H.nqubits//2
    if ansatz == "hf":
        return np.zeros(0)
    if ansatz == "product":
        return np.zeros(m-1)
    if ansatz not in ("pair", "deep", "pair2"):
        raise ValueError("unknown ansatz")
    if ansatz == "pair2" and (m != 2 or H.mapping != "jw"):
        raise ValueError("pair2 requires two spatial orbitals and JW")
    # Perturbative start only; clamp intruder-state amplitudes.
    t = np.arctan(np.clip(np.diag(H.mp2),-.7,.7))
    return np.append(t,0.) if ansatz == "deep" else t


def compile_gates(nqubits, theta, ansatz="pair", mapping="jw"):
    """nqubits counts the unreduced spin orbitals, even for the 2-site diagnostic."""
    m = nqubits//2
    if nqubits != 2*m or m < 2 or mapping not in ("jw","parity"):
        raise ValueError("invalid spin-orbital count or mapping")
    if len(theta) != (0 if ansatz == "hf" else m-1+int(ansatz == "deep")):
        raise ValueError("wrong number of angles")
    if ansatz == "pair2":
        if nqubits != 4 or mapping != "jw":
            raise ValueError("pair2 requires two spatial orbitals and JW")
        return [("ry",0,2*theta[0]), *_cx(0,1)]
    if ansatz == "hf":
        gates = [("ry",0,pi),("ry",m,pi)]
    elif ansatz == "product":
        gates = _one_hot(0,theta) + _one_hot(m,theta)
    elif ansatz in ("pair","deep"):
        gates = _one_hot(0,theta[:m-1])
        for j in range(m):
            gates.extend(_cx(j,j+m))
        if ansatz == "deep":
            # A common real singles rotation on adjacent orbitals in each spin.
            gates.extend(_givens(0,theta[-1]) + _givens(m,theta[-1]))
    else:
        raise ValueError("unknown ansatz")
    if mapping == "parity":
        for j in range(nqubits-1):
            gates.extend(_cx(j,j+1))
    return gates
