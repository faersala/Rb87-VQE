"""VQE unit and integration checks using arbitrary states and recorded histograms."""
import json
from math import cos, sin

import numpy as np
import pytest

from platform7 import chemistry, physics, vqe
from platform7.vqe.acquire import loading, sample
from platform7.vqe.measure import (allocate, full_estimate, full_plan,
                                   projected_plan, projected_estimate)


def pair_amplitudes(t, u, mapping):
    a = np.zeros(64)
    for i, amp in enumerate([cos(t)*cos(u), sin(t), cos(t)*sin(u)]):
        x = (1<<i) | (1<<(i+3))
        if mapping == "parity":
            for j in range(5):
                x ^= ((x>>j)&1)<<(j+1)
        a[x] = amp
    return a


@pytest.mark.parametrize("mapping", ["jw", "parity"])
def test_compiled_real_pair_state(mapping):
    t, u = -.33, .45
    gates = vqe.compile_gates(6, [t,u], mapping=mapping)
    assert {op[0] for op in gates} == {"ry", "cz"}
    rho, survival, info = physics.prepare(gates, physics.build(6), ideal=True)
    a = pair_amplitudes(t,u,mapping)
    np.testing.assert_allclose(rho, np.outer(a,a), atol=1e-13)
    assert survival == pytest.approx(1)
    assert info["cz"] == (6 if mapping=="jw" else 11)
    # Nontrivial entanglement at every site across the one-site partition
    # in this JW test instance. All one-site reduced matrices are diagonal.
    if mapping=="jw":
        for i in range(6):
            assert 0 < np.sum(a[((np.arange(64)>>i)&1)==1]**2) < 1


@pytest.mark.parametrize("ansatz", ["deep", "product"])
def test_particle_conservation(ansatz):
    angles = [.71, -.23] + ([.8] if ansatz=="deep" else [])
    gates = vqe.compile_gates(6, angles, ansatz)
    rho, _, info = physics.prepare(gates, physics.build(6), ideal=True)
    allowed = [(1<<i)+(1<<(3+j)) for i in range(3) for j in range(3)]
    assert np.trace(rho[np.ix_(allowed,allowed)]).real == pytest.approx(1)
    assert info["cz"] == (14 if ansatz=="deep" else 6)


def test_pair_pauli_observables_and_spectators():
    h = chemistry.build("LiH", 1.6)
    q,_ = np.linalg.qr(np.random.default_rng(7).normal(size=(3,3)))
    h = chemistry.rotate(h,q)
    hw = physics.build(6)
    # Mix an out-of-sector coherent contaminant into a real paired state.
    # Such coherences can contaminate an unprojected XXXX measurement.
    a = pair_amplitudes(.31, -.67, "jw")
    x = np.zeros_like(a)
    x[[0, 27, 4, 31]] = [.5, -.5, .5, .5]
    rho = .8*np.outer(a,a) + .2*np.outer(x,x)
    plan = projected_plan(3, False, 0., 0.)
    probs, _ = physics.probabilities(rho, 1., plan[0], hw, ideal=True)
    test = projected_estimate(plan, probs, h)
    assert test["projection"] == pytest.approx(.8)
    for grouped in (True,False):
        shift, groups = full_plan(h, False, grouped)
        full, _ = physics.probabilities(np.outer(a,a), 1., [b for b,_ in groups], hw, ideal=True)
        value, _ = full_estimate((shift, groups), full, 0., 0.)
        assert value == pytest.approx(test["energy"], abs=1e-12)


def test_asymmetric_readout_inverse():
    fp, fn = .05, .17
    channel = np.array([[1-fp,fn], [fp,1-fn]])
    confusion = np.kron(channel, channel)
    h = chemistry.build("H2", .74)
    hw = physics.build(2)
    rho, _, _ = physics.prepare(vqe.compile_gates(4, [.38], "pair2"), hw, ideal=True)
    shift, groups = full_plan(h, True, True)
    probs, _ = physics.probabilities(rho, 1., [b for b,_ in groups], hw, ideal=True)
    value, _ = full_estimate((shift,groups), probs, 0., 0.)
    noisy = probs @ confusion.T
    recovered, _ = full_estimate((shift,groups), noisy, fp, fn)
    assert recovered == pytest.approx(value, abs=1e-12)
    plan = projected_plan(2, True, fp, fn)
    probs, _ = physics.probabilities(rho, 1., plan[0], hw, ideal=True)
    estimate = projected_estimate(plan, probs @ confusion.T, h)
    assert estimate["energy"] == pytest.approx(value, abs=1e-12)
    assert estimate["projection"] == pytest.approx(1)


def test_ideal_diagnostic_and_reduction():
    h = chemistry.build("H2", .74)
    energies = []
    for ansatz, n in (("pair",4),("pair2",2)):
        result = vqe.solve(h, physics.build(n), 71031, ansatz=ansatz,
                           ideal=True, exact=True, sweeps=1)
        assert result["analytic"] and result["shots"] == result["loads"] == 0
        assert result["energy"] == pytest.approx(result["raw_energy"], abs=1e-12)
        energies.append(result["energy"])
    assert energies[0] < h.hf
    assert energies[0] == pytest.approx(energies[1], abs=1e-12)


def test_no_hidden_postselection(monkeypatch):
    # Deterministic readout identifies every branch in this artificial channel.
    rng = np.random.default_rng(71031)
    hw = dict(declared=.26,ready=.19,load_s=.1)
    monkeypatch.setattr(physics, "prepare", lambda *a,**kw: (None,.7,dict(single=2,seconds=.01)))
    monkeypatch.setattr(physics, "probabilities", lambda *a,**kw:
                        (*[np.eye(4)[i:i+1] for i in range(3)], [dict(seconds=.02)]))
    counts,cost = sample([],hw,["ZZ"],np.array([12000]),rng)
    assert 0 < cost["good"] < cost["ready"] < cost["declared"] < 12000
    assert cost["declared"] + cost["timeouts"] == 12000
    assert counts[0].tolist() == [cost["good"], cost["ready"]-cost["good"],
                                 cost["declared"]-cost["ready"],0]
    assert cost["seconds"] == pytest.approx(.03*cost["declared"]+.1*cost["loads"])
    assert cost["single"] == 2*cost["declared"]


def test_loading_limit_and_budgets():
    rng = np.random.default_rng(71032)
    hist, launches, loads = loading(rng,np.array([5,6]),0.,0.)
    assert hist[:,-1].tolist() == [5,6]
    assert launches.sum() == 0 and loads.tolist() == [80,96]
    for rule in ("equal", "weighted"):
        for total in range(3,500):
            requests = allocate(total,np.array([.4,1.e-9,2.5]),rule)
            assert requests.min() >= 1 and requests.sum() == total
    h = chemistry.build("H2", .74)
    hw = physics.build(4)
    with pytest.raises(ValueError):
        vqe.solve(h,hw,7,exact=True)
    out = vqe.solve(h,hw,7,train=1,final=1)
    assert out["energy"] is None and out["status"] == "training_failed"
    assert out["failed_calls"] == len(out["history"])
    assert out["history"][-1]["failure"] == "budget_below_groups"


@pytest.mark.parametrize("mode,optimizer", [("detect","rotosolve"),("readout","spsa")])
def test_physical_run_replay_and_costs(mode,optimizer):
    h = chemistry.build("LiH", 1.6, orbitals="mp2")
    hw = physics.build(6, profile="fast")
    settings = dict(mode=mode, optimizer=optimizer, sweeps=1, train=36000, final=24000)
    out = vqe.solve(h,hw,71031,**settings)
    assert json.loads(json.dumps(out,allow_nan=False))["status"] == "ok"
    assert out == vqe.solve(h,hw,71031,**settings)
    assert out["history"][-1]["stage"] == "remeasure"
    assert out["shots"] == 60000 and out["updates"] > 0
    assert out["seconds"] == pytest.approx(
        sum(row["seconds"] for row in out["history"]) + out["controller_s"])
    assert out["ready"] <= out["declared"] <= out["loads"]
    for row in out["history"]:
        assert np.asarray(row["counts"]).sum() == row["declared"]
        assert sum(row["requested"]) == row["shots"]
        assert row["shots"] == row["timeouts"] + row["declared"]
        assert row["loads"] <= 16*row["shots"]
    row = out["history"][-1]
    rotated = chemistry.rotate(h, np.array(out["rotation"]))
    n = row["full_groups"]
    counts = np.asarray(row["counts"])
    energy,se = full_estimate(full_plan(rotated,False,True),counts[:n],0.,0.)
    assert energy == pytest.approx(out["raw_energy"], abs=1e-12)
    assert se == pytest.approx(out["raw_se"], abs=1e-12)
    if mode == "detect":
        assert out["orbital_optimization"] and len(counts) == n+25
        plan = projected_plan(3,False,hw["false_positive"],hw["false_negative"])
        estimator = projected_estimate(plan,counts[n:],rotated)
        assert estimator["energy"] == pytest.approx(out["energy"], abs=1e-12)
        assert estimator["se"] == pytest.approx(out["se"], abs=1e-12)


def test_squared_moments_and_differential():
    from platform7.vqe.measure import _squared_moments
    a = np.array([.2,-.3,.5])
    a /= np.linalg.norm(a)
    ij = np.triu_indices(3,1)
    moments = np.r_[a*a, 2*np.outer(a,a)[ij]]
    coeffs = np.array([1.,-.3,-.45,.1,.2,.35])
    pure,_,_ = _squared_moments(moments[:3], moments[3:], coeffs)
    assert pure == pytest.approx(moments, abs=1e-12)
    mixed = moments*.75
    mixed[:3] += .05
    _,_,gradient = _squared_moments(mixed[:3], mixed[3:], coeffs)
    for delta,g in zip(np.eye(6)*1e-6, gradient):
        values = [_squared_moments(x[:3], x[3:], coeffs)[1] for x in (mixed+delta, mixed-delta)]
        assert (values[0]-values[1])/2e-6 == pytest.approx(g, abs=1e-8)
    hw = physics.build(4)
    h = chemistry.build("H2", .74)
    out = vqe.solve(h, hw, 71032, mode="distill", train=20000, final=10000, sweeps=1)
    assert np.isfinite(out["undistilled_energy"]) and np.isfinite(out["se"])
    assert out["energy"] != out["undistilled_energy"]
