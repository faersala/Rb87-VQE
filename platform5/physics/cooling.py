"""87Rb vapor → D2 MOT → D1 gray molasses → 852 nm traps → D2 PGC.

Rates are in s^-1. Input frequencies use Hz. No file I/O or fitting.
Reference and validity limits: docs/Rb-冷源设计.md.
"""

from math import exp, pi, sqrt, tau

import numpy as np
from scipy.constants import atomic_mass, g, h, k, physical_constants, torr
from scipy.linalg import expm
from scipy.special import gammainc

MU_HZ = physical_constants['Bohr magneton'][0] / h


def _geometry(c):
    """Infer waist and depth from the supplied radial and axial frequencies."""
    t, a = c['trap'], c['constants']
    wr, wz = tau*t['radial_Hz'], tau*t['axial_Hz']
    waist = a['trap_m']*wr/(sqrt(2)*pi*wz)
    depth = a['mass_kg']*(wr*waist)**2/(4*k)
    return waist, depth, pi*waist**2/a['trap_m']


def _source(c):
    """Thin aperture in molecular flow, steady Rb vapor and H2 outgassing."""
    s, m = c['source'], c['constants']['mass_kg']
    T = s['room_K']
    if not 298 <= T < 312.45:
        raise ValueError('solid Rb pressure model restricted to 298–312.45 K')
    rb = sqrt(8*k*T/(pi*m))
    h2 = sqrt(8*k*T/(pi*2.016*atomic_mass))
    pressure = torr*10**(2.881+4.857-4215/T)
    conductance = pi*s['inlet_diameter_m']**2*rb/16
    rb_part = pressure*conductance/(conductance+s['pump_m3_s'])
    # The two species may see different conductances at the same port.
    h2_pump = s.get('H2_pump_m3_s', s['pump_m3_s'])
    h2_part = s['H2_load_Pa_m3_s']/h2_pump
    gam = (rb_part*rb*s['Rb_loss_m2'] + h2_part*h2*s['H2_loss_m2'])/(k*T)
    return dict(vapor_Pa=pressure, Rb_Pa=rb_part, H2_Pa=h2_part,
                density_m3=rb_part*s['Rb_fraction']/(k*T), thermal_m_s=rb,
                lifetime_s=1/gam, cross_bracket_s=[0.5/gam, 2/gam])


def _mot(c, source):
    """Find the head-on stopping speed with finite detuning and magnetic gradient."""
    a, b = c['constants'], c['mot']
    m, lam, nu = a['mass_kg'], a['D2_m'], a['D2_Hz']
    radius = b['beam_radius_m']
    s, d, G = b['s_per_beam'], b['detuning_Hz']/nu, b['gradient_T_m']
    vr = h/(m*lam)
    base = 1 + 6*s
    denom = base + 4*d*d
    R = pi*nu*s/denom
    gamma = -16*pi*s*d*vr/(lam*denom**2)
    omega2 = gamma*lam*MU_HZ*G
    # Each axis sees absorption shot noise and one third of all emission noise.
    temperature = 2*m*R*vr**2/(k*gamma)
    sigma = sqrt(k*temperature/(m*omega2))

    # Integrate from the entrance plane at -radius until the first turning point.
    def passes(u):
        dx = 2*radius/c['numerics']['mot_steps']
        for j in range(c['numerics']['mot_steps']):
            shift = (u/lam+MU_HZ*G*((j+.5)*dx-radius))/nu
            acc = pi*nu*s*vr*(1/(base+4*(d-shift)**2)-1/(base+4*(d+shift)**2))
            u2 = u*u + 2*acc*dx
            if u2 <= 0:
                return False
            u = sqrt(u2)
        return True
    lo, hi = 0., 100.  # Numerical search range in m/s.
    for _ in range(20):
        mid = .5*(lo+hi)
        if passes(mid):
            hi = mid
        else:
            lo = mid
    # Maxwell flux through projected sphere area. Ignore impact parameter.
    q = m*lo**2/(2*k*c['source']['room_K'])
    rate = pi*radius**2*source['density_m3']*source['thermal_m_s']*gammainc(2,q)
    # dN/dt=R-aN-bN² with fixed rms size and N(0)=0.
    loss = 1/source['lifetime_s']
    beta = b['beta_m3_s']/(2*sqrt(pi)*sigma)**3
    disc = sqrt(loss**2+4*beta*rate)
    e = exp(-disc*b['mot_s'])
    pop = 2*rate*(1-e)/(loss*(1-e)+disc*(1+e))
    return dict(v_capture_m_s=lo, loading_s_inv=rate, temp_K=temperature,
                radius_m=sigma, population=pop, damping_s_inv=gamma,
                cloud_center_m3=pop/(sqrt(2*pi)*sigma)**3)


def _bath(m, wavelength, cfg):
    """Asymptotic temperature in a velocity-damped recoil bath, in K."""
    # dv = -gamma*v dt + sqrt(2*D_v) dW. D_v from two recoil kicks/event.
    gamma = cfg['damping_s_inv']
    return (h/wavelength)**2/(3*m*k)*cfg['scatter_s_inv']/gamma


def _release(T, U, energy, samples):
    """Single/double loss branching in a thermal pair conditioned on contact.

    samples in dimensionless units: shared potential, center and relative
    velocities, initial v·u and post-event scattering cosine.
    """
    W, V2, u2, dot, cosine = samples
    maximum = W+(V2+u2+2*abs(dot))/4
    good = maximum < U/T
    if not good.any():
        raise ValueError('insufficient bound atom pairs')
    new = u2 + 2*energy/T
    cm = W+(V2+new)/4
    half = .5*np.sqrt(new*V2)*abs(cosine)
    count = (cm+half >= U/T).astype(int)+(cm-half >= U/T)
    return np.bincount(count[good], minlength=3)/good.sum()


def _advance(prob, dt, rate, loss, pair, single, double):
    """Column generator with a reflecting occupation cutoff at len(prob)-1."""
    Q = np.zeros((len(prob),len(prob)))
    for n in range(len(prob)):
        if n+1 < len(prob):
            Q[n+1,n] = rate
        if n:
            Q[n-1,n] = n*loss + n*(n-1)/2*pair*single
        if n>=2:
            Q[n-2,n] = n*(n-1)/2*pair*double
        Q[n,n] = -Q[:,n].sum()
    return expm(dt*Q)@prob


def _validate(c):
    """Check physical signs and solver-specific counts without mutating inputs."""
    if c['species'] != '87Rb':
        raise ValueError('Rb-87 source only')
    for key in ('occupancy_max', 'pair_samples', 'time_bins', 'mot_steps'):
        count = c['numerics'][key]
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 1:
            raise ValueError(f'numerics.{key} must be a positive integer')
    for name in ('constants', 'trap', 'source', 'mot', 'gm', 'pgc'):
        for key, value in c[name].items():
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f'{name}.{key} must be a real scalar')
            if (name, key) == ('source', 'H2_load_Pa_m3_s') and value == 0:
                # Controlled limiting case: Rb vapor still scatters.
                continue
            sign = -1 if (name, key) == ('mot', 'detuning_Hz') else 1
            if not 0 < sign*value < np.inf:
                raise ValueError(f'{name}.{key}')
    if c['source']['Rb_fraction'] > 1 or c['numerics']['occupancy_max'] < 2:
        raise ValueError('invalid enrichment or occupancy cutoff')


def solve(seed, cfg):
    """Return a new finite-time occupancy distribution and motional state.

    The caller provides the complete Rb source specification. No values are
    cached across configurations. The seed controls the thermal pair ensemble.
    """
    c = cfg
    _validate(c)
    a, t = c['constants'], c['trap']
    grey, pgc, num = c['gm'], c['pgc'], c['numerics']
    source = _source(c)
    mot = _mot(c, source)
    w, U, zr = _geometry(c)
    m = a['mass_kg']
    Tg = _bath(m,a['D1_m'],grey)
    Tr = _bath(m,a['D2_m'],pgc)
    duration = grey['load_s']
    gamma = grey['damping_s_inv']
    excess = h*(grey['detuning_Hz']-t['shift_Hz_K']*U)/k
    if excess <= 0:
        raise ValueError('light-assisted scattering requires positive in-trap detuning')

    rng = np.random.default_rng(seed)
    n = num['pair_samples']
    V, u, X = rng.standard_normal((3,n,3))
    samples = ((X*X).sum(axis=1)/4,(V*V).sum(axis=1),(u*u).sum(axis=1),
               (V*u).sum(axis=1),rng.uniform(-1,1,n))
    # 24-point interpolation table, using common random numbers across temperatures.
    temperatures = np.geomspace(min(mot['temp_K'],Tg), max(mot['temp_K'],Tg), 24)
    table = np.array([_release(x,U,excess,samples) for x in temperatures])

    def pair_rate(T, beta):
        sig = sqrt(k*T/m)
        return beta*(tau*t['radial_Hz'])**2*(tau*t['axial_Hz'])/(2*sqrt(pi)*sig)**3

    p = np.zeros(num['occupancy_max']+1)
    p[0] = 1.
    loss = 1/source['lifetime_s']
    bins = np.linspace(0, duration**.25,num['time_bins']+1)**4
    integrated, edge = 0., 0.
    trace = []
    for j,(left,right) in enumerate(zip(bins,bins[1:])):
        dt = right-left
        time = .5*(right+left)
        A = -np.expm1(-gamma*time)
        T = Tg+(mot['temp_K']-Tg)*exp(-2*gamma*time)
        # Expansion under isotropic velocity damping and diffusion.
        var = mot['radius_m']**2 + k/m*(mot['temp_K']*(A/gamma)**2 +
              2*Tg/gamma*(time-2*A/gamma-np.expm1(-2*gamma*time)/(2*gamma)))
        sag = g/gamma*(time-A/gamma)
        density = mot['population']*exp(-loss*time-sag*sag/(2*var))/(tau*var)**1.5
        speed = sqrt(8*k*T/(pi*m))
        # Effective optical capture: geometrical crossing, at least one scattering
        # event, and a trappable total energy in the local harmonic bath.
        arrived = density*pi*w*w*speed*(-np.expm1(-grey['scatter_s_inv']*2*w/speed))
        rate = arrived*gammainc(3,U/T)
        _, single, double = [np.interp(T,temperatures,col) for col in table.T]
        pair = pair_rate(T,grey['collision_m3_s'])
        p = _advance(p,dt,rate,loss,pair,single,double)
        integrated += dt*rate
        edge = max(edge,p[-1])
        if (j+1) % max(1,num['time_bins']//16) == 0:
            trace.append(dict(midpoint_s=time, temp_K=T, rms_m=sqrt(var),
                              sag_m=sag, capture_s_inv=rate, single_at_end=p[1]))

    before = p.copy()
    T = Tg + (mot['temp_K']-Tg)*exp(-2*gamma*duration)
    # D2 PGC: conservative two-atom loss channel and no further supply.
    bins = np.linspace(0,pgc['pgc_s'],num['time_bins']+1)
    for left,right in zip(bins,bins[1:]):
        temp = Tr + (T-Tr)*exp(-2*pgc['damping_s_inv']*.5*(left+right))
        p = _advance(p,right-left,0.,loss,pair_rate(temp,pgc['collision_m3_s']),0.,1.)
    final = Tr+(T-Tr)*exp(-2*pgc['damping_s_inv']*pgc['pgc_s'])
    if edge > 1e-4:
        raise ValueError(f'occupation cutoff not resolved, peak boundary mass {edge}')
    return dict(
        temp_K=final, loading=float(p[1]), rate_s=integrated/duration,
        load_s=duration, pgc_s=pgc['pgc_s'], mot_s=c['mot']['mot_s'],
        cycle_s=c['mot']['mot_s']+duration+pgc['pgc_s'],
        lifetime_s=source['lifetime_s'],depth_K=U, waist_m=w,
        radial_Hz=t['radial_Hz'],axial_Hz=t['axial_Hz'],rayleigh_m=zr,
        vacuum=source,mot=mot,gm_temp_K=T,release_over_U=excess/U,
        pair_probability=_release(T,U,excess,samples).tolist(),
        mean_arrivals=integrated,occupation_gm=before.tolist(),
        occupation=p.tolist(),edge_probability=edge,trace=trace,
        parity_limit=.5*(-np.expm1(-2*integrated)),
    )
