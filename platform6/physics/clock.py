"""Single-clock-state-qubit QSP execution with correlated pulse errors."""
from functools import lru_cache
from math import ceil, cos, exp, pi, sin, sqrt, tau

import numpy as np
from scipy.constants import k

from .raman import KEYS, LEVELS, pumping, vector_fraction
from .rydberg import SAMPLES_HZ

ENSEMBLE_SEED = 670089


def materialize(sequence, ideal, gauge=False):
    """Track Rz(frame) on the left; discharge it with two physical pi pulses."""
    pulses, frame, updates = [], 0., 0

    def quantize(angle):
        return angle if ideal else round(angle*LEVELS/tau)*tau/LEVELS

    if gauge:
        # Only the modulo sum of encoded phase increments is used. A rotation
        # of the initial diagonal state about Z changes no population/coherence.
        frame = -sum(quantize((angle+pi) % tau-pi) for axis, angle in sequence if axis == "z")
    for axis, angle in sequence:
        angle = (angle+pi) % tau - pi
        if axis == "z":
            frame += quantize(angle)
            updates += 1
        elif axis in ("x", "y"):
            azimuth = (pi/2 if axis == "y" else 0.) + (pi if angle < 0 else 0.)
            if angle:
                pulses.append((abs(angle), quantize(azimuth-frame)))
        else:
            raise ValueError("expected x/y/z rotation")
    frame = (frame+pi) % tau - pi
    if abs(frame) > 1e-12:
        pulses.extend([(pi, 0.), (pi, quantize(frame/2))])
    return pulses, updates


@lru_cache(16)
def _draw(controls, temp, noise, draws, seed):
    p = dict(zip(KEYS, controls))
    rng = np.random.default_rng(seed)
    relative = 1 + noise * p["fractional_rabi"] * rng.normal(size=draws)
    if relative.min() <= 0:
        raise ValueError("nonpositive Raman amplitude")
    bias = p["bias"] + noise * p["field_rms"] * rng.normal(size=draws)
    offset = p["quadratic"] * (bias**2 - p["bias"]**2)
    offset += noise * p["dls_hz"] * rng.normal(size=draws)
    rms = p["doppler_angle"]/p["raman_m"] * sqrt(k*temp/p["mass"])
    offset += rms * rng.normal(size=draws)
    return relative, offset


@lru_cache(1024)
def _phase(seed, i, draws, sigma):
    rng = np.random.default_rng([seed, i, 1])
    return np.exp(1j * sigma * rng.normal(size=draws))


def evolve(sequence, hw, noise=1., ideal=False, composite=False, gauge=False):
    """Quasi-static amplitude, field, Stark and Doppler; independent phase per pulse."""
    pulses, updates = materialize(sequence, ideal, gauge)
    if composite:
        from math import acos
        corrected = []
        for angle, phase in pulses:
            phi = round(acos(-angle/(4*pi))*LEVELS/tau)*tau/LEVELS if not ideal else acos(-angle/(4*pi))
            corrected.extend([(angle/2, phase), (pi, phase+phi), (tau, phase+3*phi),
                              (pi, phase+phi), (angle/2, phase)])
        pulses = corrected
    if ideal:
        a, b = 1., 0.
        for angle, phi in pulses:
            u = cos(angle/2)
            v = -1j*sin(angle/2)*complex(cos(phi), sin(phi))
            a, b = u*a-v.conjugate()*b, v*a+u*b
        ket = np.array([a, b])
        rho, survival, seconds = np.outer(ket, ket.conj()), 1., 0.
    else:
        if hw["atoms"] != 1:
            raise ValueError("signal variants require a one-site configuration")
        p = hw["local"]
        controls = tuple(p[key] for key in KEYS)
        temp, lifetime = hw["temperature_k"], hw["lifetime_s"]
        z, survival, seconds, heat = pumping(controls, temp, hw["depth_k"], lifetime)
        draws, seed = hw.get("control_draws", 256), hw.get("control_seed", ENSEMBLE_SEED)
        area, offset = _draw(controls, temp+heat/3, noise, draws, seed)
        a, b = np.ones(draws, complex), np.zeros(draws, complex)
        elapsed, total = 0., 0.
        for i, (angle, phi) in enumerate(pulses):
            # Effective square with finite duration (>=40 ns), amplitude and duty.
            # Two 12 ns linear edges remove 15 ticks of full-scale area.
            ticks = max(50, 15 + ceil(SAMPLES_HZ * angle/(tau*p["rabi"])))
            dt = ticks / SAMPLES_HZ
            active = (ticks - 15) / SAMPLES_HZ
            amplitude = round(4095 * angle/(tau*p["rabi"]*active)) / 4095
            rabi = amplitude * p["rabi"] * (active / dt)
            omega = area*rabi
            norm = np.hypot(omega, offset)
            sine = np.divide(np.sin(pi*dt*norm), norm, out=np.full_like(norm, pi*dt),
                             where=norm != 0)
            u = np.cos(pi*dt*norm) - 1j*offset*sine
            v = -1j*omega*sine * complex(cos(phi), sin(phi)) * _phase(seed, i, draws, p["phase"]*noise)
            a, b = u*a-v.conj()*b, v*a+u.conj()*b
            # Finite blanking between successive phase/amplitude commands.
            gap = 8e-9 if i+1 < len(pulses) else 0.
            phase = np.exp(-1j*pi*gap*offset)
            a *= phase
            b *= phase.conj()
            elapsed += dt + gap
            total += tau * rabi*dt
        weights = np.exp(-area * total * p["d1"]/p["detuning"])
        survival *= weights.mean() * exp(-elapsed/lifetime)
        ket = np.array([a, b])
        pure = (ket * weights) @ ket.conj().T / weights.sum()
        trapping = hw["scatter_hz"] * hw.get("spin_fraction", vector_fraction())
        contrast = exp(-elapsed*trapping)
        rho = np.eye(2)*.5 + (pure-np.eye(2)*.5)*z*contrast
        seconds += elapsed
    return dict(p0=1., rho0=rho, rho1=np.eye(2)*.5, target=0,
                survival=float(survival), seconds=seconds, single=len(pulses),
                virtual_z=updates, depth=len(pulses), cz=0)
