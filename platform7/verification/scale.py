"""Post-acceptance LiH active-space comparison, isolated from optimization.

Run only after the formal sweep. No trial parameters, reference eigenvectors
or measurement outcomes are written. This is a classical capacity calculation.
"""
import json

import numpy as np

from ..chemistry import build
from ..vqe.circuit import compile_gates, initial
from ..vqe.measure import projected_plan
from .reference import TOL, diagonalize


def capacity(h):
    """Extrema over normalized real sums of |i_alpha i_beta> at fixed orbitals.

    Successive one-hot rotations can put an arbitrary signed amplitude on each
    orbital, up to overall sign. The circuit copies each occupied bit to beta.
    Restricting H to this subspace gives the energy minimum. The largest
    singular value of the restricted ground-space basis gives the maximum
    possible overlap, independently of the energy minimum.
    """
    fci, ground, matrix = diagonalize(h)
    paired = np.arange(h.active)*(h.active+1)
    block = matrix[np.ix_(paired, paired)]
    emin = float(np.linalg.eigvalsh(block)[0])
    fmax = float(np.linalg.norm(ground[paired, :], ord=2)**2)
    if emin < fci-1e-9 or emin > h.hf+1e-9 or fmax > 1+1e-9:
        raise ArithmeticError("inconsistent pair-subspace bounds")
    return dict(fci=fci, pair_energy_bound=emin, pair_error_mha=1000*(emin-fci),
                pair_fidelity_bound=fmax, ground_dimension=ground.shape[1])


def resources(h):
    # The count is independent of the numeric values of the variational angles.
    angles = initial(h, "pair")
    gates = compile_gates(h.nqubits, angles, "pair", h.mapping)
    ry = sum(g[0] == "ry" for g in gates)
    cz = sum(g[0] == "cz" for g in gates)
    m, n = h.active, h.nqubits
    settings = projected_plan(m, False, 0., 0.)[0]
    if ry+cz != len(gates) or len(settings) != 1+4*m*(m-1):
        raise ArithmeticError("unexpected pair circuit or measurement plan")
    item = np.dtype(np.complex128).itemsize
    return dict(parameters=len(angles), ry=ry, cz=cz,
                terms=len(h.terms), full_groups=len(h.groups),
                projected_groups=len(settings), pair_dimension=m,
                singlet_dimension=m*(m+1)//2, fock_dimension=1 << n,
                statevector_bytes=item*(1 << n), density_matrix_bytes=item*(1 << (2*n)))


def comparison():
    rows = []
    for r in (1.60, 3.30):
        subset = []
        for m in (3, 4, 5):
            h = build("LiH", r, active=m, basis="sto-3g", orbitals="mp2", mapping="jw")
            row = dict(name=h.molecule, r=r, active=m, nqubits=h.nqubits,
                       active_indices=h.active_indices, hf=h.hf,
                       **resources(h), **capacity(h))
            if subset and row["fci"] > subset[-1]["fci"]+1e-8:
                raise ArithmeticError("non-monotone FCI in nested active spaces")
            subset.append(row)
        for row in subset:
            row["truncation_mha"] = 1000*(row["fci"]-subset[-1]["fci"])
        rows.extend(subset)
    return dict(
        scope="Offline exact bounds only. No hardware, VQE optimization, shots or noise.",
        model="LiH STO-3G, frozen Li 1s, two active electrons, fixed MP2 virtual rotation, JW pair",
        units="Angstrom, total Hartree (including nuclear repulsion), errors in mHa",
        ground_tolerance_ha=TOL,
        interpretation=[
            "Energy minimum and fidelity maximum are separate extrema at fixed orbitals.",
            "Truncation is relative to five active orbitals at the same distance and frozen core.",
            "Four spatial orbitals retain just one member of the degenerate pi pair.",
            "Ry and CZ count compiled gates for one preparation, excluding basis changes.",
            "Full terms include identity. Projected groups are an alternative acquisition plan.",
            "Bytes denote one dense complex128 array, excluding workspace and overhead."
        ],
        rows=rows,
    )


if __name__ == "__main__":
    print(json.dumps(comparison(), indent=2, allow_nan=False))
