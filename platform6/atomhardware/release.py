"""Clear unbound GM atoms before D2 illumination. Frequencies in Hz."""
from math import exp, expm1, pi, sqrt, tau

import numpy as np
from scipy.constants import g, k
from scipy.stats import binom
from platform5.physics import cooling


def release(cfg, source, delay, scatter_hz, recoil):
    """Propagate GM distribution through a dark gravity purge and the original D2 PGC."""
    gm, pgc, c = cfg["gm"], cfg["pgc"], cfg["constants"]
    mot, T = source["mot"], source["gm_temp_K"]
    var_v = k*T/c["mass_kg"]
    t, gamma = gm["load_s"], gm["damping_s_inv"]
    # Same OU density as P5 at the end of GM. Include position/velocity covariance.
    a = -expm1(-gamma*t)
    var = mot["radius_m"]**2 + k/c["mass_kg"]*(mot["temp_K"]*(a/gamma)**2 +
          2*T/gamma*(t-2*a/gamma-expm1(-2*gamma*t)/(2*gamma)))
    cov = k/c["mass_kg"]*(mot["temp_K"]*a*(1-a)+T*a**2)/gamma
    radius2 = var+2*cov*delay+var_v*delay**2
    sag = g*((t-a/gamma)/gamma+a*delay/gamma+delay**2/2)
    # Ignore cloud depletion and chamber-wall absorption, counting every later
    # crossing (even one too fast for capture) as a potential collision.
    density = mot["population"]*exp(-sag**2/(2*radius2))/(tau*radius2)**1.5
    speed = g*(a/gamma+delay)+sqrt(8*var_v/pi)
    rate = density*pi*source["waist_m"]**2*speed

    gm_pop = np.array(source["occupation_gm"])
    n = np.arange(len(gm_pop))
    # Dark trap recoil per atom. Neglect evaporation and inelastic multi-atom
    # collisions here; quantify adversarial removal of every multi-site in audit.
    hot = T + 2*recoil*scatter_hz*delay/3
    stay = exp(-delay/source["lifetime_s"])
    population = binom.pmf(n[:, None], n, stay) @ gm_pop
    Tr = cooling._bath(c["mass_kg"], c["D2_m"], pgc)
    steps = cfg["numerics"]["time_bins"]
    dt = pgc["pgc_s"]/steps
    for j in range(steps):
        temp = Tr + (hot-Tr)*exp(-2*pgc["damping_s_inv"]*(j+.5)*dt)
        sig = sqrt(k*temp/c["mass_kg"])
        rate_pair = (pgc["collision_m3_s"]*(tau*source["radial_Hz"])**2
                     *(tau*source["axial_Hz"])/(2*sqrt(pi)*sig)**3)
        population = cooling._advance(population, dt, 0., 1/source["lifetime_s"],
                                      rate_pair, 0., 1.)
    final = Tr+(hot-Tr)*exp(-2*pgc["damping_s_inv"]*pgc["pgc_s"])
    return dict(source, cycle_s=source["cycle_s"]+delay, temp_K=final,
                occupation=population.tolist(), loading=float(population[1]),
                residual_m3=density, residual_crossings_hz=rate,
                sag_m=sag, rms_cloud_m=sqrt(radius2))
