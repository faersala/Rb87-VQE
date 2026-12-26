"""Parameter updates from measured costs or measured projected observables only."""
from itertools import combinations
from math import cos, sin, pi

from scipy.optimize import minimize
import numpy as np



def rotosolve(values, centre):
    # The useful signal on a one-hot coordinate contains frequencies 1 and 2.
    # For a different ansatz or noisy nonlinear ratios this is a local surrogate.
    offsets = np.arange(5)*2*pi/5
    grid = np.linspace(-pi/2,pi/2,2049)
    fit = sum(np.mean(values*np.cos(k*offsets))*np.cos(k*grid)
              + np.mean(values*np.sin(k*offsets))*np.sin(k*grid)
              for k in (1,2))
    return float(centre + grid[np.argmin(fit)])


def _orbit_rotation(params, m):
    rotation = np.eye(m)
    for (i,j),a in zip(combinations(range(m),2),params):
        c,s = cos(a),sin(a)
        rotation[:,[i,j]] = rotation[:,[i,j]] @ [[c,-s],[s,c]]
    return rotation


def orbital_step(H, moments, prior):
    """Rotate integrals for a fixed set of estimated pair populations and coherences."""
    def objective(params):
        r = prior @ _orbit_rotation(params,H.active)
        h = r.T @ H.h1 @ r
        # Only (ij|ij) and (ii|ii) are needed. Contract in the two pair slots.
        factors = np.einsum('ai,bj->abij',r,r).reshape((H.active**2,-1))
        tmp = H.eri.reshape(factors.shape) @ factors
        exchange = np.sum(factors*tmp,axis=0).reshape(h.shape)
        diagonal = 2*np.diag(h)+np.diag(exchange)
        off = exchange[np.triu_indices(H.active,1)]
        return float(np.r_[diagonal,off] @ moments)
    start = np.zeros(H.active*(H.active-1)//2)
    result = minimize(objective,start,method="BFGS",options=dict(maxiter=60,gtol=1.e-7))
    if result.fun >= objective(start):
        return prior
    return prior @ _orbit_rotation(result.x,H.active)
