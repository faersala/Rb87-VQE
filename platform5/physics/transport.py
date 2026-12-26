"""Classical 87Rb handoff and finite-depth transport, SI, x horizontal, z optical."""

import math

import numpy as np
from scipy.constants import g, k
from scipy.optimize import brentq
from scipy.special import gammainc, gammaincinv


def _axial_extrema(depth, rayleigh):
    """Return the stable and unstable on-axis heights, in ascending |z|."""
    # x = -z / z_R. The axial restoring acceleration peaks at x = 1/sqrt(3).
    def balance(x):
        return 2 * depth * x / (rayleigh * (1 + x*x)**2) - g

    turn = 1 / math.sqrt(3)
    if balance(turn) <= 0:
        raise ValueError("gravity exceeds the maximum axial restoring force")
    upper = (2 * depth / (g * rayleigh))**(1 / 3)
    near = brentq(balance, 0., turn, xtol=1e-15)
    far = brentq(balance, turn, upper, xtol=1e-15)
    return -near * rayleigh, -far * rayleigh


def _geometry(source, cfg):
    """Return potential per unit mass, dimensions, frequencies and gravity saddle."""
    if cfg["species"] != "87Rb":
        raise ValueError("expected 87Rb trap configuration")
    for key in ("mass_kg", "wavelength_m"):
        if not 0 < cfg[key] < math.inf:
            raise ValueError(f"invalid {key}")
    keys = ("temp_K", "lifetime_s", "depth_K", "radial_Hz", "axial_Hz", "waist_m")
    for key in keys:
        if not 0 < source[key] < math.inf:
            raise ValueError(f"invalid {key}")
    # Positive depth/mass in m²/s². The nominal frequencies are independent checks.
    depth = k * source["depth_K"] / cfg["mass_kg"]
    waist = source["waist_m"]
    rayleigh = math.pi * waist**2 / cfg["wavelength_m"]
    wr = math.sqrt(4 * depth) / waist
    wz = math.sqrt(2 * depth) / rayleigh
    axis = cfg.get("gravity_axis", "y")
    if axis == "z":
        _, saddle_z = _axial_extrema(depth, rayleigh)
        saddle = g * saddle_z - depth / (1 + (saddle_z / rayleigh)**2)
        return depth, waist, rayleigh, wr, wz, saddle, saddle_z
    if axis != "y":
        raise ValueError("gravity_axis must be y or z")
    # Lowest gravitational saddle in the y-z plane, where rho = 1.
    q = (2 * math.sqrt(2) * depth / (math.e * g * waist)) ** (2 / 3)
    if q <= 1:
        raise ValueError("gravity too large for near-axis trap model")
    saddle_y = -waist * math.sqrt(q / 2)
    saddle = -depth / (math.e * q) + g * saddle_y
    return depth, waist, rayleigh, wr, wz, saddle, saddle_y


def _profile(u):
    return u**3 * (10 + u * (-15 + 6 * u))


def _interval(p, n):
    z = 1.95996398454
    d = 1 + z*z/n
    mid = (p + z*z/(2*n))/d
    half = z * math.sqrt((p*(1-p)+z*z/(4*n))/n)/d
    return [max(0., mid-half), min(1., mid+half)]


def solve(
    seed,
    source,
    cfg,
    distance_m,
    duration_s,
    n,
    *,
    return_samples=False,
    step_scale=1.,
    trajectory="smooth",
    registration_sigma_m=None,
    power_rms=None,
):
    """Return aggregate and optionally surviving xyz and velocity arrays, shape (kept,3).

    Positions relative to the final trap; velocity in the lab frame. Input temperature
    describes atoms already trapped. No automatic substitution if there are no survivors.
    The call specifies distance, duration and sample count. Optional alignment and
    power settings override the injected trap specifications for this call only.
    """
    if registration_sigma_m is None:
        registration_sigma_m = cfg["registration_sigma_m"]
    if power_rms is None:
        power_rms = cfg["moving_power_relative_rms"]
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 200_000:
        raise ValueError("n must be a positive bounded integer")
    n = int(n)
    if not (0 < duration_s < math.inf and 0 <= distance_m < math.inf
            and 0 < step_scale <= 2 and 0 <= registration_sigma_m < math.inf
            and 0 <= power_rms <= 0.5 and trajectory in ("smooth", "linear")):
        raise ValueError("invalid transport settings")
    depth, w, zr, wr, wz, barrier, height_limit = _geometry(source, cfg)
    axial = cfg.get("gravity_axis", "y") == "z"
    gy, gz = (0., g) if axial else (g, 0.)
    freq = max(wr, wz)
    handoff = cfg["handoff_fraction_each"]
    if not 0 < cfg["max_step_rad"] < math.inf:
        raise ValueError("invalid max_step_rad")
    if not 0 < handoff < 0.5:
        raise ValueError("each handoff must occupy less than half of the move")
    intervals = max(
        math.ceil(24 / handoff),
        math.ceil(duration_s * freq / (cfg["max_step_rad"] * step_scale)),
    )
    if intervals > 100_000:
        raise ValueError("duration requires >100000 time slices")
    dt = duration_s / intervals
    u = np.arange(intervals + 1) / intervals
    a = _profile(np.clip(np.minimum(u, 1-u) / handoff, 0, 1))
    s = np.clip((u - handoff)/(1 - 2*handoff), 0, 1)
    path = distance_m * (_profile(s) if trajectory == "smooth" else s)

    # Independent substreams for preparation, moving trap errors and background gas.
    prep, align, gas = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    beta_inv = k * source["temp_K"] / cfg["mass_kg"]
    if axial:
        equilibrium, _ = _axial_extrema(depth, zr)
        minimum = g * equilibrium - depth / (1 + (equilibrium / zr)**2)
        cut = (barrier - minimum) / beta_inv
    else:
        cut = (depth + barrier + g*g/(2*wr**2)) / beta_inv
    if cut <= 0:
        raise ValueError("no harmonic preparation region")
    z6 = prep.normal(size=(6, n))
    energy_draw = gammaincinv(3, prep.random(n) * gammainc(3, cut))
    z6 *= np.sqrt(2 * beta_inv * energy_draw / np.sum(z6**2, axis=0))
    x, y, z, vx, vy, vz = z6
    x /= wr
    y /= wr
    z /= wz
    if axial:
        z += equilibrium
    else:
        y -= g / wr**2
    ox, oy = align.normal(0, registration_sigma_m, size=(2, n))
    # Lognormal power has mean 1 and coefficient of variation power_rms.
    sigma = math.sqrt(math.log1p(power_rms**2))
    power = np.exp(align.normal(0, sigma, n) - sigma*sigma/2)

    def energy(center):
        invq = 1 / (1 + (z / zr)**2)
        return ((vx**2 + vy**2 + vz**2) / 2 + g*(z if axial else y)
                - depth*invq*np.exp(-2*((x-center)**2+y**2)*invq/w**2))

    def accel(i):
        iq = 1 / (1 + z**2 / zr**2)
        c = 2 * iq / w**2
        dx = x - (path[i] + ox)
        dy = y - oy
        rho = c*(dx**2 + dy**2)
        amp = depth*a[i]*power*iq*np.exp(-rho)
        fx = dx*amp
        fy = dy*amp
        fz = amp*(1 - rho)
        if a[i] < 1:
            # Static endpoint beams and the moving beam are intensity-added.
            dx0 = x - (0. if u[i] < .5 else distance_m)
            rho0 = c*(dx0**2 + y**2)
            amp0 = depth*(1-a[i])*iq*np.exp(-rho0)
            fx += dx0*amp0
            fy += y*amp0
            fz += amp0*(1-rho0)
        return -2*c*fx, -2*c*fy - gy, -2*z*iq*fz/zr**2 - gz

    initial = energy(0)
    ax, ay, az = accel(0)
    for j in range(1, intervals+1):
        vx += .5*dt*ax
        vy += .5*dt*ay
        vz += .5*dt*az
        x += dt*vx
        y += dt*vy
        z += dt*vz
        ax, ay, az = accel(j)
        vx += .5*dt*ax
        vy += .5*dt*ay
        vz += .5*dt*az

    final = energy(distance_m)
    height = z if axial else y
    bound = (final < barrier) & (height > height_limit)
    gas_p = math.exp(-duration_s/source["lifetime_s"])
    keep = bound & (gas.random(n) < gas_p)
    count = int(keep.sum())
    xyz = np.column_stack((x[keep]-distance_m, y[keep], z[keep]))
    vel = np.column_stack((vx[keep], vy[keep], vz[keep]))
    mass_over_k = cfg["mass_kg"]/k
    temps = vel.var(axis=0, ddof=1)*mass_over_k if count > 1 else None
    delta = (final[keep]-initial[keep])*mass_over_k
    summary = dict(
        seed=int(seed), n=n, kept=count, distance_m=distance_m, duration_s=duration_s,
        trajectory=trajectory, dt_s=dt, intervals=intervals, handoff_s=handoff*duration_s,
        registration_sigma_m=registration_sigma_m, moving_power_rms=power_rms,
        survival=count/n, ci95=_interval(count/n,n), capture=float(bound.mean()),
        background_survival=gas_p, expected_survival=float(bound.mean())*gas_p,
        escaped=int(n-bound.sum()), background_lost=int(bound.sum()-count),
        initial_temp_K=source["temp_K"], temp_K=float(temps.mean()) if count > 1 else None,
        temp_xyz_K=temps.tolist() if count > 1 else None,
        heating_K=float(delta.mean()) if count else None,
        heating_se_K=float(delta.std(ddof=1)/math.sqrt(count)) if count > 1 else None,
        position_mean_m=xyz.mean(axis=0).tolist() if count else None,
        velocity_mean_m_s=vel.mean(axis=0).tolist() if count else None,
        position_rms_m=np.sqrt((xyz**2).mean(axis=0)).tolist() if count else None,
        velocity_rms_m_s=np.sqrt((vel**2).mean(axis=0)).tolist() if count else None,
        radial_Hz=wr/math.tau, axial_Hz=wz/math.tau, rayleigh_m=zr,
        radial_relative_difference=wr/(math.tau*source["radial_Hz"])-1,
        axial_relative_difference=wz/(math.tau*source["axial_Hz"])-1,
        saddle_above_bottom_K=(barrier+depth)*mass_over_k,
    )
    if axial:
        summary.update(gravity_axis="z", equilibrium_z_m=equilibrium,
                       saddle_z_m=height_limit,
                       barrier_above_minimum_K=(barrier - minimum)*mass_over_k)
    return (summary, xyz, vel) if return_samples else summary
