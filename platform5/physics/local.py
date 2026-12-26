"""87Rb local physics. All inputs are supplied by the caller, in SI units."""

from math import cos, exp, pi, sin, sqrt, tau

import numpy as np
from scipy.constants import h, k, physical_constants
from scipy.linalg import expm
from scipy.special import gammainc, gammaincinv, j0, j1


# Five significant figures, matching the historical g2-g1 ≈ 1 model.
ZEEMAN_HZ_T = round(physical_constants["Bohr magneton"][0] / h, -6)


def vacuum_survival(duration, lifetime):
    return exp(-duration/lifetime)


def recoil_kelvin(p):
    return (h / p["lambda2"])**2 / (2 * p["mass"] * k)


def _rate(p, sat, offset):
    gamma = p["d2"]
    return pi * gamma * sat / (1 + sat + (2 * offset / gamma)**2)


def depump(p):
    """Eight ground sublevels, column convention. Isotropic D2 F'=2 depump."""
    m = np.arange(-2, 3)
    # Ground F=1,2 columns. Each row describes decay of one excited m'.
    branch = np.zeros((5, 8))
    for i, excited in enumerate(m):
        for j, ground in enumerate([-1, 0, 1, *m]):
            q = excited - ground
            if abs(q) > 1:
                continue
            if j < 3:
                cg = ((4-ground**2)/6 if q == 0 else
                      (2+q*ground)*(3+q*ground)/12)
            else:
                cg = (ground**2/6 if q == 0 else
                      (2-q*ground)*(3+q*ground)/12)
            branch[i, j] = 0.5 * cg
    # Isotropic light and reciprocity. Count scattered photons on an extra row.
    coupling = branch / branch.sum(axis=0)
    rates = np.r_[np.full(3, _rate(p, p["pump_sat"]*(5/12)/(1/4), p["hfs"])),
                  np.full(5, _rate(p, p["pump_sat"], 0))]
    Q = np.zeros((9, 9))
    Q[:8, :8] = (branch.T @ coupling - np.eye(8)) * rates
    Q[8, :8] = rates
    return expm(Q * p["pump"])


def selective_pi(p, state, addressed):
    """Population transfer by one m-resolved pulse, with spontaneous scattering."""
    rate = p["selective"]
    shift = ZEEMAN_HZ_T * p["bias"]  # Hz per m, (g2-g1) mu_B/h in Hz/T times B
    for m in (-1, 0, 1):
        d = (m-addressed)*shift / rate
        transfer = sin(pi/2 * sqrt(1+d*d))**2 / (1+d*d)
        a, b = m+1, m+5
        jump = transfer * (state[a]-state[b])
        state[a] -= jump
        state[b] += jump
    mean = pi*p["d1"]/p["detuning"]
    state[:8] = np.exp(-mean)*state[:8] + (-np.expm1(-mean))/8
    state[8] += mean


def after_pumping(temp, depth, lifetime, recoil, state, duration):
    # Scalar mean recoil margin; heating estimate conditional on a bound atom.
    heat = 2*recoil*state[8]
    thermal = gammainc(3, max(0., depth-heat)/temp) / gammainc(3, depth/temp)
    alive = thermal*vacuum_survival(duration, lifetime)
    return dict(prep_error=1-alive*state[1], prep_loss=1-alive, prep_s=duration,
                prep_ground=(alive*state[:8]).tolist(), prep_photons=state[8],
                prep_heat_K=heat)


def driven(p, rng, temp, lifetime, angle, sequence):
    """Apply the specified (area, phase) sequence. Return the output-frame twirl."""
    n = p["trials"]
    area = np.maximum(0., rng.normal(1, p["fractional_rabi"], n))
    freq = p["rabi"]
    duration = sum(step for step, _ in sequence)/(tau*freq)
    # Quasi-static field shift, trap-induced residual DLS and two-photon Doppler.
    b = p["bias"]
    d = p["quadratic"] * ((b+rng.normal(0,p["field_rms"],n))**2-b*b)
    d += rng.normal(0,p["dls_hz"]*freq/1e6,n)
    d += rng.normal(0,p["doppler_angle"]/p["raman_m"] * sqrt(k*temp/p["mass"]),n)
    d /= freq
    norm = np.hypot(area,d)
    # SU(2) first column [a,beta], second column [-beta*,a*].
    a, beta = np.ones(n,complex), np.zeros(n,complex)
    for theta, axis in sequence:
        ph = rng.normal(axis,p["phase"],n)
        # The exact zero-frequency limit is finite.
        s = np.divide(np.sin(theta*norm/2), norm, where=norm>0,
                      out=np.full_like(norm, theta/2))
        u = np.cos(theta*norm/2)-1j*d*s
        v = -1j*s*area*np.exp(1j*ph)
        a, beta = u*a-v.conj()*beta, v*a+u.conj()*beta
    # Each scattering event is counted as a flag, no artificial recovery.
    sc = tau*p["d1"]*freq*area/p["detuning"]
    keep = np.exp(-duration*(sc+1/lifetime))
    # Error U U_target^dagger, twirled in output frame.
    c, s = cos(angle/2), sin(angle/2)
    x, y = c*a-1j*s*beta.conj(), 1j*s*a.conj()+c*beta
    twirl = np.array([x.real**2,y.imag**2,y.real**2,x.imag**2])*keep
    fidelity = (keep+2*twirl[0])/3
    loss = -np.expm1(-duration/lifetime)
    return dict(single=fidelity.mean(), single_loss=loss,
                single_leakage=1-loss-keep.mean(), single_pauli=twirl.mean(axis=1).tolist(),
                single_s=duration, single_se=fidelity.std(ddof=1)/sqrt(n),
                transfer=np.mean(abs(beta)**2*keep))


def scatter(p, rng, temp, depth, recoil, label):
    """An exposure has a single hyperfine and recoil history across all ports."""
    n = p["trials"]
    sat, det = p["probe_sat"],p["probe_hz"]
    bright_rate = _rate(p,sat,det)
    depump = _rate(p,sat*(1/4)/.7,det+p["excited"])
    dark_rate = _rate(p,sat*(5/12)/.7,det+p["excited"]-p["hfs"])
    if label == "dark":
        tdark = np.minimum(rng.exponential(2/dark_rate,n),p["exposure"])
        bright_s = p["exposure"]-tdark
    elif label == "bright":
        bright_s = np.minimum(rng.exponential(2/depump,n),p["exposure"])
    elif label == "present":
        # Population image with repumper. Initial bright transfer assumed fast.
        bright_s = np.full(n,p["exposure"])
    else:
        raise ValueError("unknown scattering state")
    # Isotropic harmonic diffusion in six scaled quadratures. A photon adds
    # 2 E_rec in expectation. Noncentral chi-square via parallel + 5 transverse.
    energy = temp*gammaincinv(3,rng.random(n)*gammainc(3,depth/temp))
    thermal_loss = np.zeros(n,bool)
    photons = np.zeros(n,int)
    dt = p["exposure"]/p["windows"]
    for i in range(p["windows"]):
        start = p["exposure"]-bright_s if label == "dark" else 0
        lit = np.clip((i+1)*dt-start,0.,bright_s) - np.clip(i*dt-start,0.,bright_s)
        events = rng.poisson((bright_rate+depump)*lit+dark_rate*np.maximum(0.,dt-lit))
        photons += events
        variance = events*recoil/3
        energy = ((np.sqrt(energy)+np.sqrt(variance)*rng.normal(size=n))**2
                  + variance*rng.chisquare(5,n))
        thermal_loss |= energy >= depth
    return photons, thermal_loss


def efficiency(p):
    """Marginal probability of one detected electron at one objective."""
    aperture = (1-sqrt(1-p["na"]**2))/2
    z = tau*p["na"]*p["roi_radius"]/p["lambda2"]
    return aperture*p["transmission"]*p["qe"]*(1-j0(z)**2-j1(z)**2)


def detect(p, photons, ports):
    """Binomial thinning without replacement, with independent electronics."""
    eta = efficiency(p)
    if not 0 <= eta*len(ports) <= 1:
        raise ValueError("collection exceeds photon budget")
    remaining = photons
    signal, background = [], []
    for index, rng in enumerate(ports):
        noise = (rng.poisson(p["background"]*p["pixels"]*p["exposure"],len(photons))
                 + rng.normal(0,p["noise"]*sqrt(p["pixels"]),len(photons)))
        # P(port i | not in earlier ports), equivalent to one multinomial draw.
        hit = rng.binomial(remaining, eta / (1-index*eta))
        remaining = remaining-hit
        signal.append(hit)
        background.append(noise)
    return np.array(signal), np.array(background)
