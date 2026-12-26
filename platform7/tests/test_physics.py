"""Independent observables and resource invariants. No chemistry or reference data."""
from functools import reduce
from itertools import product
import json
from math import pi

import numpy as np
import pytest
from scipy.stats import binom

from platform7.physics import build, prepare, probabilities, operating_point, _gram
from platform7.hardware.motion import DEST, ENVELOPE


def test_sorting_and_geometry():
    table = json.loads(DEST.read_text())
    assert len(table) == len(ENVELOPE)
    for m,(distance,time) in zip(table,ENVELOPE):
        assert m["distance_m"] == pytest.approx(distance*1e-6)
        assert m["duration_s"] == pytest.approx(time*1e-6)
        assert m["handoff_s"] > 14.184e-6 and m["initial_temp_K"] == 16e-6
    for n in (2,4,6,8):
        hw = build(n,"fast")
        json.dumps(hw,allow_nan=False)
        assert .3 <= hw["ready"] < hw["declared"] < 1
        assert hw["declared"] == pytest.approx(binom.sf(n-1,hw["atoms"],hw["site_declared"]))
        assert hw["ready"] < hw["declared"]*(hw["site_ready"]/hw["site_declared"])**n
        assert 0 < hw["halo"] < hw["load_halo"] < .01
        assert hw["load_s"] > .76 and hw["read_s"] > hw["exposure_s"]
        a = hw["layout"]
        assert len(a["edges"]) == n*(n-1)//2
        assert a["sort"]["capture"] < 1
        assert max(map(abs,a["load_x_um"]+a["home_x_um"])) < 88
        for pair,route in a["edges"].items():
            i,j = map(int,pair.split(","))
            x,y = route["center_um"]
            assert min(abs(u-x) for u in a["home_x_um"]) >= 8
            u,v = sorted(a["home_x_um"][q] for q in (i,j))
            t = np.linspace(0,1,101)
            d = hw["spacing_m"]*5e5
            left,right = u*(1-t)+(x-d)*t, v*(1-t)+(x+d)*t
            assert np.min(right-left) >= 2*d-1.e-12
            for q,b in enumerate(a["home_x_um"]):
                if q in (i,j):
                    continue
                assert np.min(np.hypot(np.array([left,right])-b,y*t)) > 5


def test_density_and_bases_against_direct_amplitudes():
    hw = build(4,"fast")
    X = np.array([[0,1],[1,0]])
    Y = np.array([[0,-1j],[1j,0]])
    Z = np.diag([1,-1])
    operators = {"rx":X,"ry":Y,"rz":Z}
    gates = [("ry",0,.7),("rz",0,-.4),("rx",2,1.2),("cz",0,2),
             ("ry",1,.2),("rx",0,2.6),("rz",2,.8),("cz",1,0),("rx",3,-.6)]
    state = np.eye(16,dtype=complex)[0]
    for name,q,a in gates:
        if name == "cz":
            k = np.arange(16)
            state *= 1-2*((k>>q)&(k>>a)&1)
        else:
            op = [np.eye(2)]*4
            op[q] = np.cos(a/2)*np.eye(2)-1j*np.sin(a/2)*operators[name]
            state = reduce(np.kron,reversed(op)) @ state
    rho,p,stats = prepare(gates,hw,ideal=True)
    assert p == 1 and stats["cz"] == 2
    np.testing.assert_allclose(rho,np.outer(state,state.conj()),atol=1.e-13)
    bases = list(product("XYZ",repeat=4))
    actual,_ = probabilities(rho,p,bases,hw,ideal=True)
    r = {"X":np.array([[1,1],[1,-1]])/np.sqrt(2),
         "Y":np.array([[1,-1j],[1,1j]])/np.sqrt(2),"Z":np.eye(2)}
    for row,b in zip(actual,bases):
        expected = abs(reduce(np.kron,[r[k] for k in reversed(b)]) @ state)**2
        np.testing.assert_allclose(row,expected,atol=1.e-13)


def test_loss_mixture_and_clocks():
    hw = build(6,"fast")
    gates = [("ry",1,pi/2),("cz",1,0),("ry",0,-pi/2),("cz",0,3)]
    rho,v,log = prepare(gates,hw)
    assert np.trace(rho) == pytest.approx(1)
    np.testing.assert_allclose(rho,rho.conj().T,atol=1e-13)
    assert np.min(np.linalg.eigvalsh(rho)) > -1e-12 and 0 < v < .999
    assert log["cz"] == 2 and log["moves"] == 8 and log["echo"] == 24
    assert log["single"] == 2+24+6 and log["pulses"] == 2+5*(24+6)
    assert log["seconds"] > 566e-6+2*sum(hw["layout"]["edges"][k]["duration_s"]
                                        for k in ("0,1","0,3"))
    bases = ["ZZZZZZ","YYYYYY","YXIIIZ"]
    joint,counts = probabilities(rho,v,bases,hw)
    good,lost,failed,c = probabilities(rho,v,bases,hw,conditional=True)
    precision = hw["ready"]/hw["declared"]
    np.testing.assert_allclose(joint,precision*(v*good+(1-v)*lost)+(1-precision)*failed,
                               atol=1.e-14)
    assert np.max(abs(joint-good)) > 1.e-6
    for m in (good,lost,failed,joint):
        assert np.min(m) >= 0
        np.testing.assert_allclose(m.sum(axis=1),1)
    assert c == counts and [k["single"] for k in counts] == [0,6,2]
    assert counts[0]["seconds"] == hw["read_s"] < counts[1]["seconds"]
    assert counts[1]["seconds"] == counts[2]["seconds"]


def test_nonideal_gram_and_rate():
    hw = build(6,"fast")
    _,temp,_,w,_ = operating_point(hw)
    g,dt = _gram(temp,hw["depth_k"],hw["spacing_m"],hw["rise_s"],1.,True)
    assert 0 < w < 1 and dt == pytest.approx(152.e-9)
    assert np.linalg.eigvalsh(g).min() >= -1.e-12
    assert g.diagonal().real.max() <= 1+1.e-12 and g.diagonal().real.min() < .999
    assert np.real(g[3,0]) < -.9
    v = np.array([1,1,1,-1])
    f = (v@g@v+np.trace(g)).real/20
    assert .97 < f < 1


def test_camera_and_hidden_events():
    hw = build(4,"fast")
    rho = np.diag(np.eye(16)[1])
    good,lost,_,_ = probabilities(rho,1.,["ZZZZ"],hw,conditional=True)
    assert good[0,1::2].sum() == pytest.approx(1-hw["false_negative"])
    assert good[0].reshape(-1,4)[:,2:].sum() == pytest.approx(hw["false_positive"])
    assert lost[0,1::2].sum() < good[0,1::2].sum()
    for fault in ("mixed","empty"):
        other = build(4,"fast",fault=fault)
        a,_ = probabilities(rho,0,["ZZZZ"],other)
        assert not np.allclose(a,lost)


def test_invalid_hardware_and_pairs():
    for a in [dict(nqubits=3),dict(nqubits=6,echo_t2_s=2),dict(nqubits=6,noise=-1),
              dict(nqubits=4,profile="ideal")]:
        with pytest.raises(ValueError):
            build(**a)
    hw = build(4,"fast")
    with pytest.raises(ValueError):
        prepare([("cz",0,0)],hw)
