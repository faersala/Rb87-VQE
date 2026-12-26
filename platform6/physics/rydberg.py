"""Rb-C1: reuse the P5 non-Hermitian Hamiltonian, retaining coherent errors."""
from functools import lru_cache
import json
from math import pi, sqrt, tau
from pathlib import Path

import numpy as np
from scipy.constants import k
from scipy.ndimage import gaussian_filter1d

from platform5.physics import blockade

ROOT = Path(__file__).resolve().parents[2] / "platform5"
ATOM = json.loads((ROOT / "atoms/Rb87.json").read_text())
BEAM = json.loads((ROOT / "hardware/R1.json").read_text())
DRIVE = json.loads((ROOT / "protocols/batch.json").read_text())
CAT = json.loads((ROOT / "hardware/commercial/catalog.json").read_text())
CZ = DRIVE["cz"] | {key: ATOM[key] for key in ("hfs_hz", "intermediate_s", "rydberg_s")}
CZ.update({key: val for key, val in BEAM["calibrated_targets"].items()
           if key.startswith("ramsey_")})
SAMPLES_HZ = CAT["gate_awg"]["sample_Msps"] * 1e6
PULSE_SEED = 670086


def sampled_drive(rise_s):
    """P5 protocols.pulse waveform sampled on a finite AWG, Gaussian AOM model."""
    if not 9e-9 <= rise_s <= 100e-9:
        raise ValueError("Rb-C1 blue rise time out of range")
    ns, peak, width, offset, depth, slope = DRIVE["pulse"]["control"]
    samples = round(ns * 1e-9 * SAMPLES_HZ)
    duration = samples / SAMPLES_HZ
    omega = blockade.rabi(CZ)
    x = omega * ((np.arange(samples) + .5) / SAMPLES_HZ - duration / 2)
    edge = np.cosh(width * duration * omega / 2) ** -CZ["sech_exponent"]
    g = peak * (np.cosh(width*x) ** -CZ["sech_exponent"] - edge) / (1-edge)
    delta = omega * (offset - depth / np.cosh(slope*x)**2)

    def stark(envelope):
        return tau * (CZ["ir_hz"]**2 - (CZ["blue_hz"]*envelope)**2) / (4*CZ["red_hz"])

    rates = stark(g) - delta
    if np.max(abs(rates)) > tau * 20e6 or max(g) > 1:
        raise ValueError("envelope exceeds Rb-C1 RF limit")
    iq = g * np.exp(1j * (np.cumsum(rates)-rates/2) / SAMPLES_HZ)
    iq = np.round(iq * 2047) / 2047
    actual = gaussian_filter1d(iq, rise_s*SAMPLES_HZ/2.5631, mode="constant")
    slope = np.gradient(np.unwrap(np.angle(actual))) * SAMPLES_HZ
    return duration, abs(actual), stark(abs(actual)) - slope


@lru_cache(32)
def cz_channel(temperature_k, depth_k, spacing_m, rise_s, noise=1., draws=128,
               seed=PULSE_SEED):
    """Average K_i K_j* (Schur channel) on |00>,|01>,|10>,|11> before projection."""
    if not 0 < temperature_k < depth_k or not 0 < spacing_m < 1e-3 or draws < 2:
        raise ValueError("check temperature, spacing and draw count")
    duration, g, delta = pulse = sampled_drive(rise_s)
    rng = np.random.default_rng(seed)
    # R1 Gaussian waist, thermal harmonic approximation in the destination trap.
    well = BEAM["trap"]
    waist = BEAM["optics"]["trap_m"] * well["radial_Hz"] / (sqrt(2)*pi*well["axial_Hz"])
    zr = pi * waist**2 / BEAM["optics"]["trap_m"]
    sep_rms = sqrt(temperature_k/depth_k) * np.array([waist/sqrt(2), waist/sqrt(2), zr])
    r = rng.normal(size=(draws, 3)) * sep_rms
    r[:, 0] += spacing_m
    vdw = tau * CZ["blockade_hz"] * (CZ["spacing_m"] / np.linalg.norm(r, axis=1))**6
    # +y blue, -z infrared. Independent orthogonal velocity components.
    waves = BEAM["lasers_nm"]
    k_eff = tau * 1e9 * np.hypot(1/waves["blue"], 1/waves["ir"])
    motion = rng.normal(size=(draws, 2)) * k_eff * sqrt(k*temperature_k/ATOM["mass_kg"])
    common = rng.normal(size=(draws, 1)) * tau * 20e3 * noise
    intensity = 1 + rng.normal(size=(draws, 2)) * blockade.intensity_rms(CZ) * noise
    if intensity.min() <= 0:
        raise ValueError("nonphysical intensity")
    fields = (motion+common, np.sqrt(intensity), vdw)
    amplitudes = []
    for i in range(0, draws, 32):
        k_diag, _, _ = blockade.propagate(CZ, pulse, tuple(v[i:i+32] for v in fields))
        amplitudes.append(k_diag)
    # Fixed virtual Z (P5); no phases extracted from individual noise draws.
    z = np.exp(1j * round(4096 * DRIVE["pulse"]["z_rad"] / tau) * tau/4096)
    amp = np.vstack(amplitudes) * [1, z, z, z*z]
    gram = amp.T @ amp.conj() / draws
    # Trace nonincrease for the Gram map reduces to four scalar inequalities.
    if np.max(gram.diagonal().real) > 1+1e-10:
        raise ArithmeticError("CZ produced population")
    return gram, duration
