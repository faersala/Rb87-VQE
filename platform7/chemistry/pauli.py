"""Linear fermion → Pauli transform with blocked alpha, beta spin order.

Internally each word is X^x Z^z, i.e. XZ = -iY at a single site.  The
transform is independent of the integrals and cached for orbital updates.
"""
from functools import lru_cache
from itertools import product

from scipy.sparse import coo_matrix
import numpy as np


def _word(x, z, n, parity):
    if parity:
        # CNOT(0,1), CNOT(1,2), ...; z transforms by inverse transpose.
        for i in range(n-1):
            x ^= ((x >> i) & 1) << (i+1)
            z ^= ((z >> (i+1)) & 1) << i
    word = "".join("IXZY"[((x >> j) & 1) + 2*((z >> j) & 1)] for j in range(n))
    return word, (-1j)**((x & z).bit_count() % 4)


def _expand(indices):
    # First half creators, second half annihilators. A creator contains
    # X_i (1+Z_i)/2; the annihilator contains X_i (1-Z_i)/2.
    terms = [(0, 0, 1.)]
    for step, i in enumerate(indices):
        op, string = 1 << i, (1 << i)-1
        sign = 1 if step < len(indices)//2 else -1
        result = []
        for x,z,c in terms:
            c *= -.5 if z & op else .5
            result.append((x ^ op, z ^ string, c))
            result.append((x ^ op, z ^ string ^ op, sign*c))
        terms = result
    return terms


@lru_cache(maxsize=8)
def _matrix(m, mapping):
    if mapping not in ("jw", "parity"):
        raise ValueError("mapping must be jw or parity")
    if m > 6:
        raise ValueError("use integrals() for >6 spatial orbitals")
    labels, rows, cols, data = {}, [], [], []

    def add(col, indices, coefficient=1.):
        for x,z,c in _expand(indices):
            label, phase = _word(x,z,2*m,mapping == "parity")
            rows.append(labels.setdefault(label,len(labels)))
            cols.append(col)
            data.append(c*coefficient*phase)

    for col, (p,q) in enumerate(product(range(m), repeat=2)):
        for s in (0,m):
            add(col,(p+s,q+s))
    for col,(p,q,r,t) in enumerate(product(range(m), repeat=4), start=m*m):
        for s,u in product((0,m), repeat=2):
            add(col,(p+s,r+u,t+u,q+s),.5)
    mat = coo_matrix((data,(rows,cols)),shape=(len(labels),m*m+m**4)).tocsr()
    mat.eliminate_zeros()
    return tuple(labels), mat


def transform(h1, eri, core, mapping):
    labels, matrix = _matrix(len(h1),mapping)
    coeff = matrix @ np.concatenate((h1.ravel(),eri.ravel()))
    if np.max(np.abs(coeff.imag)) > 1.e-10:
        raise ArithmeticError("non-Hermitian Pauli expansion")
    terms = {labels[i]:float(coeff[i].real) for i in np.flatnonzero(abs(coeff.real)>1.e-12)}
    identity = "II"*len(h1)
    terms[identity] = terms.get(identity,0.) + float(core)
    return terms


@lru_cache(maxsize=128)
def _qwc(words):
    # Greedy, longest nonidentity support first. Fill unconstrained axes with Z.
    bins = []
    for word in sorted(words,key=lambda w:(w.count("I"),w)):
        for axes, members in bins:
            if all(a == "I" or b == "I" or a == b for a,b in zip(axes,word)):
                for i,letter in enumerate(word):
                    if letter != "I":
                        axes[i] = letter
                members.append(word)
                break
        else:
            bins.append((list(word),[word]))
    return tuple(("".join(axes).replace("I","Z"),tuple(members)) for axes,members in bins)


def group(terms):
    groups = {}
    for basis, members in _qwc(tuple(k for k in terms if k.strip("I"))):
        groups.setdefault(basis,{}).update((w,terms[w]) for w in members)
    return groups
