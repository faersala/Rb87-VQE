"""Coefficient checks in all electron sectors, without accessing FCI."""
from itertools import product

import numpy as np
import pytest

from platform7.chemistry import build, integrals, rotate


def dense_paulis(ham):
    p = dict(I=np.eye(2), X=np.fliplr(np.eye(2)), Y=np.array([[0,-1j],[1j,0]]), Z=np.diag([1,-1]))
    result = np.zeros((2**ham.nqubits,)*2,dtype=complex)
    for w,c in ham.terms.items():
        matrix = c
        for axis in reversed(w):
            matrix = np.kron(matrix,p[axis])
        result += matrix
    np.testing.assert_allclose(result.imag,0.,atol=1e-12)
    return result.real


def fermionic_matrix(ham):
    # Action on occupation kets using sign of the lower-index population.
    m = ham.active
    dim = 1 << ham.nqubits
    annihilate = np.zeros((2*m,dim,dim))
    for j in range(2*m):
        for x in range(dim):
            if x & (1<<j):
                lower = (x & ((1<<j)-1)).bit_count()
                annihilate[j,x^(1<<j),x] = (-1)**lower
    h = ham.core*np.eye(dim)
    for i,j in product(range(m),repeat=2):
        for u in [0,m]:
            h += ham.h1[i,j] * (annihilate[i+u].T @ annihilate[j+u])
    for i,j,k,l in product(range(m),repeat=4):
        for u,v in product([0,m],repeat=2):
            a = annihilate[k+v] @ annihilate[i+u]
            b = annihilate[l+v] @ annihilate[j+u]
            h += .5*ham.eri[i,j,k,l]*(a.T @ b)
    return h


@pytest.mark.parametrize("name,distance,indices", [("H2",.74,(0,1)), ("LiH",1.6,(1,2,5))])
def test_mapping_and_frozen_core(name,distance,indices):
    h = build(name,distance)
    assert h.active_indices == indices
    m = h.active
    assert h.nqubits == 2*m
    h_occ = fermionic_matrix(h)
    np.testing.assert_allclose(dense_paulis(h),h_occ,atol=1e-11)
    hf = (1<<m)+1
    assert abs(h_occ[hf,hf]-h.hf) < 1e-9
    assert abs(h.hf - (-1.116759307396 if name=="H2" else -7.861864769809)) < 1e-9
    parity = build(name,distance,mapping="parity")
    bits = np.arange(2**h.nqubits)
    for i in range(1,h.nqubits):
        bits ^= ((bits>>(i-1)) & 1) << i
    np.testing.assert_allclose(dense_paulis(parity)[np.ix_(bits,bits)],h_occ,atol=1e-11)
    for data in (h,parity):
        terms = {"I"*data.nqubits:data.terms["I"*data.nqubits]}
        for basis,group in data.groups.items():
            assert set(basis) <= set("XYZ")
            for word,c in group.items():
                assert word not in terms
                assert all(x=="I" or x==y for x,y in zip(word,basis))
                terms[word]=c
        assert terms == data.terms


def test_mp2_uses_only_virtuals_and_pair_sign():
    a = build("LiH",3.3)
    h = build("LiH",3.3,orbitals="mp2")
    assert h.mp2.shape == (2,2)
    assert abs(h.mp2[0,1]) < 1e-12
    assert abs(h.mp2[0,0]) >= abs(h.mp2[1,1])
    np.testing.assert_array_equal(h.rotation[:,0],[1,0,0])
    np.testing.assert_allclose(rotate(h,h.rotation.T).eri,a.eri,atol=1e-12)
    matrix = dense_paulis(h)
    for i,j in product(range(3),repeat=2):
        ii,jj = (1<<i)+(1<<(i+3)),(1<<j)+(1<<(j+3))
        expected = h.eri[i,j,i,j] + (h.core+2*h.h1[i,i] if i==j else 0)
        assert abs(matrix[ii,jj]-expected) < 1e-11


def test_active_rotation_and_inverse():
    q,_ = np.linalg.qr(np.random.default_rng(756).normal(size=(3,3)))
    h = build("LiH",1.1,orbitals="mp2")
    new = rotate(h,q)
    assert abs(new.hf-h.hf) < 1.e-12
    np.testing.assert_allclose(new.mo_coeff,h.mo_coeff @ q,atol=1e-12)
    np.testing.assert_allclose(dense_paulis(new),fermionic_matrix(new),atol=1e-11)
    restored = rotate(new,q.T)
    np.testing.assert_allclose(restored.eri,h.eri,atol=1e-12)
    np.testing.assert_allclose(restored.h1,h.h1,atol=1e-12)
    with pytest.raises(ValueError):
        rotate(h,2*q)


def test_expand_space_and_basis():
    assert integrals("LiH",1.6,active="all").nqubits == 10
    big = integrals("H2",.74,basis="cc-pvdz",active="all")
    assert big.nqubits == 20 and big.core == pytest.approx(big.nuclear)
    partial = build("LiH",1.6,active=4)
    assert partial.nqubits == 8
    assert all(any(w[j] in "XY" for w in partial.terms) for j in range(8))


@pytest.mark.parametrize("args,kw",[
    (("H2",0.),{}),(("He",1.6),{}),(("LiH",float("nan")),{}),
    (("LiH",1.6),{"mapping":"other"}),(("H2",.74),{"active":3}),
    (("LiH",1.6),{"orbitals":"other"})])
def test_bad_requests(args,kw):
    with pytest.raises(ValueError):
        build(*args,**kw)
