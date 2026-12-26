"""Pauli acquisition plans and estimators from recorded bitstring histograms."""
from functools import lru_cache
from itertools import combinations, product
from math import sqrt

import numpy as np

from ..chemistry.pauli import group


def full_terms(H, compact):
    if not compact:
        return H.terms
    # Exact 1 alpha, 1 beta binary occupation-index encoding (2 spatial only).
    # Decompose the Hamiltonian, never its eigenstates.
    m = np.zeros((4,4))
    for i,j,k,l in product(range(2), repeat=4):
        m[i+2*j,k+2*l] = (H.h1[i,k]*(j==l) + H.h1[j,l]*(i==k)
                           + H.eri[i,k,j,l] + H.core*(i==k)*(j==l))
    axes = dict(I=np.eye(2), X=np.array([[0,1],[1,0]]),
                Y=np.array([[0,-1j],[1j,0]]), Z=np.diag([1,-1]))
    terms = {}
    for a,b in product(axes,repeat=2):
        coeff = np.sum(m*np.kron(axes[b],axes[a]))/4
        if abs(coeff)>1e-12:
            terms[a+b] = float(coeff.real)
    return terms


def full_plan(H, compact, grouped):
    terms = full_terms(H,compact)
    n = 2 if compact else H.nqubits
    if grouped:
        groups = group(terms)
        settings = list(groups.items())
    else:
        settings = [(p.replace("I","Z"), {p:v}) for p,v in terms.items() if p != "I"*n]
    return terms.get("I"*n,0.), settings


@lru_cache(maxsize=64)
def signs(n, fp, fn):
    if not 0 <= min(fp,fn) <= max(fp,fn) < 1 or fp+fn >= 1:
        raise ValueError("ill-conditioned detector")
    y = 1-2*((np.arange(1<<n)[None,:] >> np.arange(n)[:,None]) & 1)
    return (y-fn+fp)/(1-fn-fp)


def _full_weights(settings,fp,fn):
    n = len(settings[0][0])
    z = signs(n,fp,fn)
    result = np.zeros((len(settings),1<<n))
    for index,(_,terms) in enumerate(settings):
        for word,coeff in terms.items():
            support = [i for i,axis in enumerate(word) if axis!="I"]
            result[index] += coeff*np.prod(z[support],axis=0)
    return result


def _estimate(counts, weights):
    # Independent groups, but members of a group share the same bitstrings.
    n = counts.sum(axis=1)
    means = np.sum(counts*weights,axis=1)/n
    sample = np.sum(counts*(weights-means[:,None])**2,axis=1)
    se = None if n.min()<2 else sqrt(float(np.sum(sample/(n*(n-1)))))
    return float(means.sum()), se


def full_estimate(plan, counts, fp, fn):
    shift, settings = plan
    if np.min(counts.sum(axis=1)) <= 0:
        return None,None
    value,se = _estimate(counts,_full_weights(settings,fp,fn))
    return float(value + shift), se


def projected_coefficients(h1,eri):
    m = len(h1)
    return np.array([2*h1[j,j]+eri[j,j,j,j] for j in range(m)] +
                    [eri[i,j,i,j] for i,j in combinations(range(m),2)])


@lru_cache(maxsize=64)
def projected_plan(m, compact, fp, fn):
    """Estimate P H P and P by local measurements in the paired subspace.

    One diagonal Z setting, then all even-Y exchange words. Spectator
    projectors |0><0| use Z on the same shots. No preparation truth is used.
    """
    n = 2 if compact else 2*m
    occupied = [(),(0,1)] if compact else [(i,i+m) for i in range(m)]
    z = signs(n,fp,fn)
    settings = ["Z"*n]
    diagonals = []
    for subset in occupied:
        diagonals.append(np.prod([(1-z[i])/2 if i in subset else (1+z[i])/2
                                  for i in range(n)],axis=0))
    features = []
    for i,j in combinations(range(m),2):
        flip = sorted(set(occupied[i]) ^ set(occupied[j]))
        spectators = [k for k in range(n) if k not in flip]
        zero = np.prod((1+z[spectators])/2,axis=0)
        parity = np.prod(z[flip],axis=0)
        for k in range(0,len(flip)+1,2):
            for ysites in combinations(flip,k):
                sign = (-1)**(k//2+len(set(occupied[i]) & set(ysites)))
                settings.append("".join("Y" if q in ysites else "X" if q in flip
                                        else "Z" for q in range(n)))
                features.append(sign*zero*parity/(1 << (len(flip)-1)))
    return tuple(settings), np.array(diagonals), np.array(features)


def _squared_moments(population, corr, coeffs):
    """Nonlinear diagnostic on a measured real Pauli block, with delta weights."""
    m = len(population)
    ij = np.triu_indices(m,1)
    block = np.diag(population)
    block[ij] = corr/2
    block[ij[::-1]] = corr/2
    observable = np.diag(coeffs[:m])
    observable[ij] = coeffs[m:]
    observable[ij[::-1]] = coeffs[m:]
    square = block @ block
    scale = np.trace(square)
    moments = np.r_[np.diag(square),2*square[ij]]/scale
    value = float(moments @ coeffs)
    gradient = (observable @ block + block @ observable - 2*value*block)/scale
    # B_ij = B_ji = corr/2, so the two off-diagonal contributions combine.
    return moments,value,np.r_[np.diag(gradient),gradient[ij]]


def projected_estimate(plan, counts, H, distill=False):
    settings,diagonal,offdiag = plan
    n = counts.sum(axis=1)
    if n.min() <= 0:
        return dict(energy=None,se=None,projection=None,discarded=None)
    frequencies = counts/n[:,None]
    m = H.active
    per_pair = 2 if len(settings[0]) == 2 else 8
    population = diagonal @ frequencies[0]
    projection = float(population.sum())
    raw = projected_plan(m,per_pair == 2,0.,0.)[1].sum(axis=0)
    discarded = int(round(float(n[0]-raw @ counts[0])))
    if projection <= 0:
        return dict(energy=None,se=None,projection=projection,discarded=discarded)
    corr = np.sum(frequencies[1:]*offdiag,axis=1).reshape(-1,per_pair).sum(axis=1)
    moments = np.r_[population,corr]/projection
    coeffs = projected_coefficients(H.h1,H.eri)
    value = float(coeffs @ moments)
    # Delta method for the ratio. Numerator and denominator use the SAME Z shots.
    w0 = (coeffs[:m]-value) @ diagonal
    w1 = offdiag*np.repeat(coeffs[m:],per_pair)[:,None]
    _,se = _estimate(counts,np.vstack((w0,w1))/projection)
    extra = {}
    if distill:
        extra = dict(undistilled_energy=value+float(H.core), undistilled_se=se)
        moments,value,gradient = _squared_moments(population,corr,coeffs)
        w0 = gradient[:m] @ diagonal
        w1 = offdiag*np.repeat(gradient[m:],per_pair)[:,None]
        _,se = _estimate(counts,np.vstack((w0,w1)))
    return dict(energy=value+float(H.core),se=se,projection=projection,
                moments=moments.tolist(),discarded=discarded,**extra)


def allocate(total, weights, rule):
    if len(weights)>total:
        return None
    if rule not in ("weighted","equal"):
        raise ValueError("unknown sampling allocation")
    w = np.maximum(weights,1e-6) if rule == "weighted" else np.ones(len(weights))
    # One request guaranteed per group plus largest-remainder allocation.
    target = (total-len(w))*w/w.sum()
    n = np.floor(target).astype(int)+1
    n[np.argsort(n-target,kind="stable")[:total-n.sum()]] += 1
    return n


def pair_weights(H, compact):
    values = np.abs(projected_coefficients(H.h1,H.eri)[H.active:])
    p = (values+.05*max(values.max(),.01))
    repeat = 2 if compact else 8
    # 40% for populations, 60% for coherences distributed by integral magnitude.
    return np.r_[.4,np.repeat(.6*p/p.sum()/repeat,repeat)]


def full_weights(settings):
    return np.array([sum(abs(c) for c in g.values()) for _,g in settings])
