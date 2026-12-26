"""Global Rydberg drive and lab-frame electronics response."""
from math import tau
import numpy as np
from physics.blockade import rabi, propagate

def waveform(c, control, steps):
    """Dimensionless blue field and Stark-compensated drive detuning at midpoints."""
    ns, peak, width, offset, depth, slope = control
    duration = ns*1e-9
    x = duration*rabi(c) * ((np.arange(steps)+.5)/steps - .5)
    edge = np.cosh(width*duration*rabi(c)/2) ** -c["sech_exponent"]
    envelope = np.cosh(width*x) ** -c["sech_exponent"]
    g = peak*(envelope-edge)/(1-edge)
    detuning = rabi(c)*(offset - depth/np.cosh(slope*x)**2)
    return duration, g, detuning


def filtered(c, pulse, rise_s):
    """Sensitivity only. Centered Gaussian response on the complex blue drive."""
    from scipy.ndimage import gaussian_filter1d

    duration, g, delta = pulse
    dt = duration/len(g)
    # In the drive frame theta' contributes positively to H_rr.
    B = tau*c["blue_hz"]*g
    I = tau*c["ir_hz"]
    D = tau*c["red_hz"]
    rate = -delta + (I**2-B**2)/(4*D)
    theta = (np.cumsum(rate)-rate/2)*dt
    field = gaussian_filter1d(g*np.exp(1j*theta), rise_s/(2.5631*dt), mode="constant")
    actual = np.abs(field)
    actual_rate = np.gradient(np.unwrap(np.angle(field)), dt)
    return duration, actual, (I**2-(tau*c["blue_hz"]*actual)**2)/(4*D) - actual_rate


def ideal(c, control):
    pulse = waveform(c, control, c["fit_steps"])
    k, _, states = propagate(c, pulse, (np.zeros((1,2)), np.ones((1,2)),
                                       np.array([tau*c["blockade_hz"]])),
                             scattering=False, decay=False)
    return k[0], tuple(x[0] for x in states)


def calibrate(c, control):
    k, _ = ideal(c, control)
    return float(np.angle(k[0]/k[1]))
