"""Finite blockade and photon-flag dynamics. All Hamiltonians are H/hbar."""
from math import sqrt, tau
import numpy as np

def rabi(c):
    return tau * sqrt(.75) * c["blue_hz"] * c["ir_hz"] / (2*c["red_hz"])


def intensity_rms(c):
    """Convert Ramsey Gaussian variances to effective common intensity fluctuations."""
    dark = c["ramsey_dark_s"]
    result = []
    for color in ("blue", "ir"):
        variance = 2*(c[f"ramsey_{color}_s"]**-2 - dark**-2)
        if variance < 0:
            raise ValueError("single-beam variance smaller than Doppler variance")
        lightshift = tau*c[f"{color}_hz"]**2/(4*c["red_hz"])
        result.append(sqrt(variance)/lightshift)
    return np.array(result)


def evolve(h, dt):
    """Batched constant-slice exponentials. Matrices indexed by time, draw, row, col."""
    if np.isrealobj(h):
        w, v = np.linalg.eigh(h)
        inverse = v.swapaxes(-1, -2)
    else:
        w, v = np.linalg.eig(h)
        inverse = np.linalg.inv(v)
    u = (v*np.exp(-1j*dt*w)[..., None, :]) @ inverse
    state = u[0, :, :, :1]
    for matrix in u[1:]:
        state = matrix @ state
    return state[:, :, 0]


def propagate(c, pulse, fields, *, scattering=True, decay=True):
    """Return K diagonal, no-emission probabilities, and active final states per draw."""
    duration, g, delta = pulse
    dt = duration/len(g)
    doppler, amp, blockade = fields
    D = tau*c["red_hz"]
    D0 = D + tau*c["hfs_hz"]
    e = -.5j/c["intermediate_s"] if scattering else 0.
    r = -.5j/c["rydberg_s"] if decay else 0.
    B = tau*c["blue_hz"]*g[:, None]
    I = tau*c["ir_hz"]
    b, i = B*amp[:, 0], I*amp[:, 1]
    # -V^T V/(D-i Gamma_e/2) contains the off-diagonal scattering terms.
    a = -1/(4*(D+e))
    s = np.exp(1j*dt*np.sum(b**2, axis=0)/(4*(D0+e)))
    shift = (I**2-B**2)/(4*D) - delta[:, None] + r
    h = np.zeros((*b.shape, 3, 3), dtype=np.result_type(a, shift))
    h[..., 0, 0] = a*b*b
    h[..., 1, 1] = shift + a*i*i
    h[..., 2, 2] = shift + tau*c["split_hz"] + a*i*i/3
    h[..., 0, 1] = h[..., 1, 0] = a*sqrt(.75)*b*i
    h[..., 0, 2] = h[..., 2, 0] = h[..., 0, 1]/3
    excited = np.diag([0., 1., 1.])
    ha = h + doppler[:, 0, None, None]*excited
    hb = h + doppler[:, 1, None, None]*excited
    pair = np.kron(ha, np.eye(3)) + np.kron(np.eye(3), hb)
    pair += blockade[:, None, None]*np.kron(excited, excited)
    left = evolve(ha, dt)
    right = evolve(hb, dt)
    both = evolve(pair, dt)
    k = np.column_stack([s*s, s*right[:, 0], s*left[:, 0], both[:, 0]])

    def norm2(x):
        return np.sum(abs(x)**2, axis=1)

    survival = np.column_stack([abs(s)**4, abs(s)**2*norm2(right),
                                abs(s)**2*norm2(left), norm2(both)])
    return k, survival, (left, right, both)


def phase_error(k):
    return np.angle(-k[..., 3]*k[..., 0]*np.conj(k[..., 1]*k[..., 2]))


def fidelity(k, z_angle):
    """Haar average for a projected, trace-decreasing diagonal map."""
    factor = np.exp(1j*z_angle)
    tr = k @ np.array([1., factor, factor, -factor**2])
    return (np.sum(abs(k)**2, axis=-1) + abs(tr)**2)/20
