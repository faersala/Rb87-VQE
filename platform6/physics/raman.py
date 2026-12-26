"""Eight-state optical pumping and reduced one-qubit Pauli transfer matrices."""
from functools import lru_cache
from math import acos, cos, exp, pi, sin, tau

import numpy as np

from platform5.physics import local
from .rydberg import ATOM, BEAM

LEVELS = 4096
KEYS = ("pump", "pump_sat", "cycles", "selective", "d1", "d2", "detuning",
        "hfs", "lambda2", "mass", "bias", "quadratic", "rabi", "field_rms",
        "dls_hz", "phase", "doppler_angle", "raman_m", "fractional_rabi")
SEED = 670081


def rotation(angle):
    c, s = cos(angle), sin(angle)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


@lru_cache(128)
def pumping(controls, temp, depth, lifetime):
    p = dict(zip(KEYS, controls))
    pump = local.depump(p)
    state = pump @ np.r_[np.full(8, 1/8), 0.]
    for _ in range(p["cycles"]):
        for addressed in (-1, 1):
            local.selective_pi(p, state, addressed)
        state = pump @ state
    duration = p["pump"] + p["cycles"]*(p["pump"] + 1/p["selective"])
    prep = local.after_pumping(temp, depth, lifetime, local.recoil_kelvin(p), state, duration)
    p0, p1 = np.array(prep["prep_ground"])[[1, 5]]
    return (p0 - p1)/(p0 + p1), p0 + p1, duration, prep["prep_heat_K"]


@lru_cache(32768)
def driven(index, controls, temp, noise, simple):
    """Finite gate resolution and an angle-dependent P5 Pauli twirl after Ry."""
    p = dict(zip(KEYS, controls))
    for key in ("fractional_rabi", "field_rms", "dls_hz", "phase"):
        p[key] *= noise
    p["trials"] = 256
    angle = abs(index) * tau / LEVELS
    if simple:
        sequence = [(angle, 0)]
    else:
        phase = round(acos(-angle/(4*pi))*LEVELS/tau)*tau/LEVELS
        sequence = [(angle/2, 0), (pi, phase), (tau, 3*phase), (pi, phase), (angle/2, 0)]
    # Common draws for the map table. Gas losses are counted over elapsed time.
    rng = np.random.default_rng(SEED)
    gate = local.driven(p, rng, temp, np.inf, angle, sequence)
    identity, py, px, pz = gate["single_pauli"]  # X drive conjugated to +/-Y
    keep = identity + px + py + pz
    ptm = 2 * (identity + np.array([px, py, pz])) / keep - 1
    return ptm[:, None] * rotation(index*tau/LEVELS), keep, gate["single_s"]


def gate(angle, controls, temp, noise, simple):
    index = round(((angle + pi) % tau - pi) * LEVELS/tau)
    return driven(index, controls, temp, noise, simple)


def contrast(duration, hw, noise, echoed):
    """Ramsey limit without refocusing, residual drift bound with refocusing."""
    p = hw["local"]
    if echoed:
        exponent = noise**2 * duration / hw.get("echo_t2_s", 1.)
    else:
        shift = 2 * p["quadratic"] * p["bias"] * p["field_rms"]
        exponent = .5 * (tau*noise*duration)**2 * (shift**2 + p["dls_hz"]**2)
    return exp(-exponent)


def vector_fraction():
    """Spin-sensitive fraction estimate, D-line vector/scalar polarizability."""
    d1, d2 = (1/ATOM[line] - 1/BEAM["optics"]["trap_m"] for line in ("D1_m", "D2_m"))
    return 2 * ((1/d1 - 1/d2) / (1/d1 + 2/d2))**2


def coherence(duration, hw, noise, echoed):
    transverse = contrast(duration, hw, noise, echoed)
    return np.diag([transverse, transverse, 1.])


def echoed_interval(duration, hw, noise, echo_gate):
    # Midpoint + end pi gives a refocused identity, no free frame corrections.
    echo, _, _ = echo_gate
    return echo @ echo @ coherence(duration, hw, noise, True)
