"""Finite native gate model. Qubit index i denotes integer bit 1 << i.

prepare and probabilities belong to the simulator. Only sampled camera records
may cross the controller boundary. Matrix traces are for offline scoring.
"""
from functools import lru_cache
from math import cos, sin, exp, pi, tau, ceil

import numpy as np
from scipy.linalg import hadamard

from platform6.physics import raman, rydberg
from ..hardware import build

# Vector order for one density factor [00,01,10,11] -> Tr, X, Y, Z.
P = np.array([[1,0,0,1],[0,1,1,0],[0,1j,-1j,0],[1,0,0,-1]],complex)
INV = P.conj().T/2
CZ = np.array([1,1,1,-1])
I = np.eye(3)


def _rz(angle):
    c,s = cos(angle),sin(angle)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])


def _channel(ptm):
    return INV[:, :1] @ P[:1] + INV[:,1:] @ ptm @ P[1:]


@lru_cache(64)
def _pairs(n, i):
    k = np.arange(1<<n)
    x = k[(k & (1<<i)) == 0]
    base = ((x[:,None]<<n)+x[None,:]).ravel()
    return base + np.array([0, 1<<i, 1<<(n+i), (1<<i)+(1<<(n+i))])[:,None]


def _apply(rho, n, i, op):
    indices = _pairs(n,i)
    flat = rho.reshape(-1)
    flat[indices] = op @ flat[indices]


@lru_cache(128)
def _codes(n,i,j):
    k = np.arange(1<<n)
    return 2*((k>>i)&1)+((k>>j)&1)


def _phase(angle):
    return round(angle*4096/tau)*tau/4096


def _angle(angle):
    return (angle+pi)%tau-pi


@lru_cache(64)
def _gram(temp, depth, spacing, edge, noise, calibration):
    g, sec = rydberg.cz_channel(temp,depth,spacing,edge,noise)
    # Common phase calibration from a separate ensemble. No shot-dependent feedback.
    if calibration:
        pilot,_ = rydberg.cz_channel(temp,depth,spacing,edge,noise,128,720501)
        phase = _phase(-np.angle(pilot[1,0]+pilot[2,0]))
        z = np.exp(1j*phase)
        d = np.array([1,z,z,z*z])
        g = g * np.outer(d,d.conj())
    return g,sec


def operating_point(hw):
    p = hw["local"]
    controls = tuple(p[k] for k in raman.KEYS)
    t = hw["temperature_k"]
    z,s,init,heat = raman.pumping(controls,t,hw["depth_k"],hw["lifetime_s"])
    return controls, t+heat/3, z, s, init


@lru_cache(32768)
def _drive(theta, controls, temp, noise, simple):
    # Pauli-twirled, occupation-preserving conditional block. Rb-C1 phase grid.
    matrix, keep, t = raman.gate(theta,controls,temp,noise,simple)
    # Pad finite-edge ramps, pulse changes and blanking at finite DAC bandwidth.
    # Peak is reduced to conserve area at the shortest time setting.
    return matrix, keep, max(40e-9,ceil(t*1.25e9)/1.25e9)+(1 if simple else 5)*20.e-9


def _rotation(axis, angle, controls, temp, hw, ideal, simple=True):
    theta = _angle(angle)
    if ideal or hw["ablate"] == "raman":
        op, p, dt = raman.rotation(theta),1.,0.
        if not ideal:
            _,_,dt = _drive(theta,controls,temp,hw["noise"],simple)
    else:
        op, p, dt = _drive(theta,controls,temp,hw["noise"],simple)
    if axis == "rx":
        # Rotate the Ry twirl into the X drive frame.
        op = _rz(-pi/2) @ op @ _rz(pi/2)
    return op,p,dt


def prepare(gates, hw, ideal=False):
    """Return the conditional density, joint preparation survival and costs."""
    n = hw["nqubits"]
    controls, temp, z, keep, init = operating_point(hw)
    if ideal or hw["ablate"] == "init":
        z,keep = 1.,1.
    p1 = .5*(1-z)
    distribution = np.array([1.])
    for _ in range(n):
        distribution = np.kron([1-p1,p1], distribution)
    rho = np.diag(distribution.astype(complex))
    survival = keep**n
    seconds, frames = 0., np.zeros(n)
    cz = single = depth = echo = pulses = moves = 0
    p = hw["local"]
    sigma2 = p["dls_hz"]**2 + (2*p["quadratic"]*p["bias"]*p["field_rms"])**2
    trap = hw["scatter_hz"]*raman.vector_fraction()
    # The pending Z dephasing commutes through diagonal interactions.
    pending = np.ones(n)
    correction = np.zeros(n,bool)
    for name,i,a in gates:
        if not 0 <= i < n or name not in ("rx","ry","rz","cz"):
            raise ValueError("unsupported native operation")
        if name == "rz":
            angle = a if ideal else _phase(a)
            frames[i] += angle
            continue
        if name == "cz":
            j = a
            if not 0 <= j < n or j == i:
                raise ValueError("invalid CZ pair")
            idx = _codes(n,i,j)
            if ideal:
                rho *= np.outer(CZ[idx],CZ[idx])
                depth += 1
                cz += 1
                continue
            key = f"{min(i,j)},{max(i,j)}"
            track = hw["layout"]["edges"][key]
            g, gate_dt = _gram(temp,hw["depth_k"],hw["spacing_m"],hw["rise_s"],
                               hw["cz_noise"],hw["local_spots"])
            if hw["ablate"] == "cz":
                g = np.outer(CZ,CZ)
            rho *= g[idx[:,None],idx[None,:]]
            # One Y at the turnaround *after* CZ and a second at the end.
            # Quasi-static Z commutes through CZ. The pair is an identity in
            # the refocused frame. The fixed local Z corrections are tracked.
            correction[i] = correction[j] = True
            simple = hw["simple_echo"]
            eq, w, t = _rotation("ry",pi,controls,temp,hw,False,simple)
            travel = track["duration_s"]*2
            dt = travel+gate_dt+2*t
            seconds += dt
            coherence = exp(-travel/hw["echo_t2_s"] - trap*dt)
            mechanical = track["capture"]**4
            if hw["ablate"] == "motion":
                coherence = mechanical = 1.
            # Rb-C1 residual spectator coupling. Use the nearest parked site
            # at >=8 um from a 3 um blue waist. Add 1e-3 field extinction.
            leak = exp(-(8/3)**2)+1.e-3
            spectator = exp(-.5*(tau*rydberg.CZ["blue_hz"]*gate_dt*leak**2)**2)
            if hw["ablate"] == "cz":
                spectator = 1.
            echo2 = eq @ eq
            for q in range(n):
                transverse = coherence*pending[q]*(1. if q in (i,j) else spectator)
                _apply(rho,n,q,_channel(echo2 * [transverse, transverse, 1.]))
            pending.fill(1.)
            survival *= mechanical*w**(2*n)*exp(-dt*n/hw["lifetime_s"])
            single += 2*n
            echo += 2*n
            pulses += 2*n*(1 if simple else 5)
            moves += 4
            depth += 3
            cz += 1
            continue
        if not np.isfinite(a):
            raise ValueError("invalid rotation angle")
        simple = hw["profile"] != "quiet"
        op,w,t = _rotation(name,a,controls,temp,hw,ideal,simple)
        if frames[i]:
            op = op @ _rz(frames[i])
            frames[i] = 0.
        if not ideal:
            # Idling and residual addressing phase on unaddressed sites.
            drift = .5*sigma2*(tau*t*hw["noise"])**2
            leaked = .5*(.001*_angle(a)*hw["noise"])**2
            active = pending[i]
            pending *= exp(-drift-leaked-trap*t)
            pending[i] = 1.
            op = op * [active,active,1.]
            op *= exp(-trap*t)
            survival *= w*exp(-t*n/hw["lifetime_s"])
            seconds += t
        _apply(rho,n,i,_channel(op))
        single += 1
        pulses += 1 if simple or ideal else 5
        depth += 1
    # In the interaction frame, CZ local Z and commanded Rz are virtual.
    # All involved pixels close the final frame in parallel using two pi pulses.
    changed = correction | (np.abs(frames) > 1.e-14)
    count = int(changed.sum())
    if count and not ideal:
        eq,w,t = _rotation("ry",pi,controls,temp,hw,False,False)
        x,y,z = (eq @ eq).diagonal()
        final = np.diag([.5*(x+y),.5*(x+y),z])
        single += 2*count
        pulses += 10*count
        depth += 2
        seconds += 2*t
        survival *= w**(2*count)*exp(-2*t*n/hw["lifetime_s"])
        pending[~changed] *= exp(-.5*sigma2*(tau*2*t*hw["noise"])**2)
    for i in range(n):
        if pending[i] != 1 or changed[i]:
            op = _rz(frames[i])
            if changed[i] and not ideal:
                op = final @ op
            _apply(rho,n,i,_channel(op*[pending[i],pending[i],1.]))
    mass = float(np.trace(rho).real)
    if not 0 < mass <= 1+1e-8:
        raise ArithmeticError("invalid survival mass")
    seconds += 0. if ideal else init
    return rho/mass, min(1.,float(survival*mass)), dict(
        single=single, cz=cz, depth=depth, seconds=seconds, pulses=pulses, echo=echo, moves=moves)


@lru_cache(64)
def _read_index(n, bases):
    k = np.arange(1<<n)
    planes = np.array([[{"X":1,"Y":2,"Z":3,"I":3}[b] for b in row]
                       for row in bases])
    if planes.shape != (len(bases),n):
        raise ValueError("invalid measurement basis")
    bits = (k[:,None]>>np.arange(n)) & 1
    offsets = (planes*4**np.arange(n)) @ bits.T
    # Each paired row/column bit constitutes one local operator index.
    paired = [(n-1-i,2*n-1-i) for i in range(n-1,-1,-1)]
    order = [item for pair in paired for item in pair]
    return offsets, order, hadamard(1<<n,dtype=float)/(1<<n), bits


def _transform(rho, operators, n, bases):
    idx, order, h, _ = _read_index(n,bases)
    x = rho.reshape([2]*(2*n)).transpose(order).reshape(4,-1)
    for _ in range(n):
        x = (operators @ x).T.reshape(4,-1)
    moments = x.reshape(-1).real[idx]
    return moments @ h


def _faults(probs, hw, bits):
    if hw["fault"] == "mixed":
        return np.full_like(probs, 1/probs.shape[1])
    p = hw["empty_bright"]
    if hw["fault"] == "empty":
        weights = bits.sum(axis=1)
        return np.broadcast_to(p**weights*(1-p)**(bits.shape[1]-weights),probs.shape)
    # One unobserved missing site, uniform over pixels. Camera sees its dark
    # background, neighbouring marginals unchanged. No trajectory is discarded.
    bad = np.zeros_like(probs)
    k = np.arange(len(bits))
    for q in range(bits.shape[1]):
        marginal = probs + probs[:,k^(1<<q)]
        bad += marginal*np.where(bits[:,q], p, 1-p)
    return bad/bits.shape[1]


def probabilities(rho,survival,bases,hw,ideal=False,conditional=False):
    """All grouped bitstring probabilities, accounting for the camera response."""
    n = hw["nqubits"]
    bases = tuple("".join(row) for row in bases)
    if not 0 <= survival <= 1 or not bases:
        raise ValueError("invalid state weight or bases")
    controls,temp,*_ = operating_point(hw)
    ideal_read = ideal or hw["ablate"] == "readout"
    x,w,t = _rotation("ry",-pi/2,controls,temp,hw,ideal_read)
    y,_,_ = _rotation("rx", pi/2,controls,temp,hw,ideal_read)
    fp = 0. if ideal_read else hw["false_positive"]
    fn = 0. if ideal_read else hw["false_negative"]
    ops = np.zeros((4,4))
    ops[0,0] = 1.
    ops[1:,0] = fn-fp
    ops[1:,1:] = (1-fp-fn)*np.array([x[2],y[2],I[2]])
    probs = _transform(rho,ops @ P,n,bases)
    if probs.min() < -1.e-9:
        raise ArithmeticError("negative measurement probability")
    probs = np.maximum(probs,0.)
    probs /= probs.sum(axis=1,keepdims=True)
    count = np.array([b.count("X")+b.count("Y") for b in bases])
    live = (survival*w**count*np.exp(-t*n*(count>0)/hw["lifetime_s"]))[:,None]
    costs = [dict(single=int(c),cz=0,depth=int(c>0),seconds=float(t*(c>0))+
                  (0. if ideal else hw["read_s"]),pulses=int(c),echo=0,moves=0) for c in count]
    if ideal:
        return (probs, probs, probs, costs) if conditional else (probs,costs)
    bad = _faults(probs,hw,_read_index(n,bases)[3])
    analysis = (w**count*np.exp(-t*n*(count>0)/hw["lifetime_s"]))[:,None]
    if conditional:
        return analysis*probs+(1-analysis)*bad,bad,bad,costs
    valid = live*probs+(1-live)*bad
    precision = hw["ready"]/hw["declared"]
    return precision*valid+(1-precision)*bad,costs
