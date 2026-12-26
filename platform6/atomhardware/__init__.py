"""Rb-C1, using SI quantities except names explicitly marked in µs or µm."""
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, exp, expm1, isfinite, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import poisson

from platform5.physics import cooling, local, transport
from .release import release

HERE = Path(__file__).resolve().parent
P5 = HERE.parents[1] / "platform5"


@lru_cache(maxsize=1)
def _inputs():
    cal = json.loads((HERE / "calibration.json").read_text())
    for path, digest in cal["hashes"].items():
        if sha256((P5/path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Recalibrate after changes to platform5/{path}")
    return cal, json.loads((P5 / "hardware/commercial/catalog.json").read_text())


@lru_cache(maxsize=32)
def _source(pressure_scale, clearance_ms, collision_scale):
    cal, _ = _inputs()
    cfg = deepcopy(cal["cold"])
    cfg["source"]["H2_load_Pa_m3_s"] *= pressure_scale
    cfg["gm"]["collision_m3_s"] *= collision_scale
    cfg["pgc"]["collision_m3_s"] *= collision_scale
    source = (cal["source"] if pressure_scale == collision_scale == 1 else
              cooling.solve(cal["seed"], cfg))
    return release(cfg, source, clearance_ms*.001, cal["trap"]["peak_scattering_s_inv"],
                   local.recoil_kelvin(cal["local"]))


@lru_cache(maxsize=8)
def _outward(gap_um):
    cal, _ = _inputs()
    move = cal["moves"][1]
    if gap_um == 130:
        return move
    return transport.solve(move["seed"], cal["source"], cal["motion"],
                           (gap_um*1e-6-cal["spacing_m"])/2, move["duration_s"], move["n"])


def _duration(cal, catalog, mode, us):
    settings = next((c for c in catalog["camera"]["modes"] if c["name"] == mode), None)
    if settings is None or not settings["min_us"] <= us <= 300:
        raise ValueError("Unsupported camera mode or optical exposure")
    timing = catalog["integration"]
    h = settings["line_us"]
    ticks = cal["rows"]//2 + 8 + ceil(us/h) + timing["trigger_guard_lines"]
    return (ticks*h+timing["extra_processing_us"])*1e-6


def _report(mean, rms, threshold):
    """Poisson photoelectron + background and summed Gaussian read noise."""
    electrons = np.arange(120)
    return poisson.pmf(electrons, np.asarray(mean)[..., None]) @ ndtr((electrons-threshold)/rms)


@lru_cache(maxsize=48)
def _thermal_escape(exposure_us):
    """Stratify over escape using the R1 absorption/recoil Monte Carlo."""
    cal, _ = _inputs()
    p = cal["local"] | dict(exposure=exposure_us*1e-6, trials=65536)
    source = cal["source"]
    _, lost = local.scatter(p, np.random.default_rng(cal["seed"]+3), source["temp_K"],
                            source["depth_K"], local.recoil_kelvin(p), "present")
    # Jeffreys mean also for a finite Monte Carlo with no observed escapes.
    return (int(lost.sum())+.5)/(len(lost)+1)


def _camera(p, threshold, state):
    """Integrate over the first internal transition and two disjoint optical ports."""
    exposure = p["exposure"]
    bright = local._rate(p, p["probe_sat"], p["probe_hz"])
    off = local._rate(p, p["probe_sat"]*.25/.7, p["probe_hz"]+p["excited"])
    dark = local._rate(p, p["probe_sat"]*(5/12)/.7, p["probe_hz"]+p["excited"]-p["hfs"])
    eta = 2*local.efficiency(p)
    rms = p["noise"]*sqrt(2*p["pixels"])
    bg = 2*p["pixels"]*p["background"]*exposure
    empty = float(_report(bg, rms, threshold))
    lit = (bright+off)*exposure
    if not state:
        return empty, float(_report(bg+eta*lit, rms, threshold))
    x, w = np.polynomial.legendre.leggauss(32)
    times = exposure*(x+1)/2

    def conditional(start_bright):
        rate = .5*(off if start_bright else dark)
        # Atom stays in its initial state or switches once before pulse end.
        intervals = np.r_[times, exposure]
        t = intervals if start_bright else exposure-intervals
        photons = (bright+off)*t + dark*(exposure-t)
        weights = np.r_[w*rate*exposure/2*np.exp(-rate*times), exp(-rate*exposure)]
        return float(weights @ _report(bg+eta*photons, rms, threshold))

    return empty, conditional(False), conditional(True), lit


def build(*, sites=2, presence_us=130, read_us=195, mode="ultra_quiet", gap_um=130,
          pressure_scale=1., stray=1.e-6, qe_scale=1., presence_threshold=5, read_threshold=7,
          recool_ms=10, clearance_ms=55, collision_scale=1.):
    """One load per trial. A single-site output remains unmeasured at handover."""
    if type(sites) is not int or sites not in (1, 2):
        raise ValueError("Use exactly one or two working sites")
    if not (50 <= gap_um <= 160 and 0 <= pressure_scale <= 20 and 0 < qe_scale <= 1
            and 0 <= stray <= 1):
        raise ValueError("Out of design envelope")
    if recool_ms not in ((3, 5, 10) if sites == 1 else (10,)):
        raise ValueError("Unsupported post-imaging recooling time")
    if not (40 <= clearance_ms <= 80 and .5 <= collision_scale <= 2):
        raise ValueError("Invalid cloud clearance or collision sensitivity")
    for cut in (presence_threshold, read_threshold):
        if not isfinite(cut) or not 0 < cut <= 32:
            raise ValueError("Invalid electron threshold")
    cal, catalog = _inputs()
    occupancy = _duration(cal, catalog, mode, presence_us)
    detection = _duration(cal, catalog, mode, read_us)
    camera = cal["camera"][mode]
    p = cal["local"] | dict(noise=camera["rms_e"], qe=camera["qe"]*qe_scale,
                            exposure=read_us*1e-6, controller=detection-read_us*1e-6)
    source = _source(pressure_scale, clearance_ms, collision_scale)
    lifetime = source["lifetime_s"]
    reset = .002
    recool = recool_ms*.001
    presence_s = occupancy + cal["feedback_s"] + recool
    read_s = detection + cal["feedback_s"]
    empty, report = _camera(p | dict(exposure=presence_us*1e-6), presence_threshold, False)
    heat = _thermal_escape(presence_us)
    # Count all multiply occupied sites as bright but unusable. Full-pulse report
    # is retained even when a loaded atom was lost during imaging (late losses).
    single = source["loading"]
    multiple = sum(source["occupation"][2:])
    declared = (source["occupation"][0]*empty + single*report + multiple)**sites
    residual = source["residual_crossings_hz"]*(source["pgc_s"]+presence_s)
    # Treat every escape as having already reported bright. Late gas events
    # and residual-cloud encounters spoil the launch, never the declaration.
    ready = (single*max(0., report-heat)*exp(-presence_s/lifetime-residual))**sites
    scatter = local._rate(p, p["probe_sat"], p["probe_hz"])
    heating = 2*local.recoil_kelvin(p)*scatter*presence_us*1.e-6/3
    temperature = source["temp_K"]+heating*exp(-2*cal["cold"]["pgc"]["damping_s_inv"]*recool)
    empty_bright, fp, bright, photons = _camera(p, read_threshold, True)
    # The ancilla may be destroyed. Discount bright reports by full-window escape
    # risk, keeping dark false positives unchanged. Loss-time correlation unmeasured.
    read_heat = _thermal_escape(read_us)
    fn = 1-bright*(1-read_heat)
    move_in = move_out = wait_s = backaction = 0.
    read_survival = 1.
    if sites == 2:
        inward, outward = cal["moves"][0], _outward(gap_um)
        move_in, move_out = inward["duration_s"], outward["duration_s"]
        wait_s = move_in+move_out+read_s
        capture = 1.
        for m in (inward, outward):
            capture *= 1-(m["escaped"]+.5)/(m["n"]+1)
        read_survival = capture**2 * exp(-(2*(move_in+move_out)+read_s+p["exposure"])/lifetime)
        cross_section = 3*p["lambda2"]**2/(2*pi)
        radiation = photons*cross_section/(4*pi*(gap_um*1e-6)**2)
        beam = local._rate(p, stray*p["probe_sat"], p["probe_hz"])*p["exposure"]
        backaction = -expm1(-radiation-beam)
    return dict(ready=ready, declared=declared, atoms=sites,
                load_s=reset+source["cycle_s"]+presence_s, presence_s=presence_s,
                read_survival=read_survival, wait_s=wait_s, read_s=read_s,
                read_spacing_m=gap_um*1e-6, spacing_m=cal["spacing_m"],
                move_in_s=move_in, move_out_s=move_out, backaction=backaction,
                rise_s=cal["rise_s"], temperature_k=temperature, lifetime_s=lifetime,
                depth_k=source["depth_K"], scatter_hz=cal["trap"]["peak_scattering_s_inv"],
                local=p, exposure_s=p["exposure"], empty_bright=empty_bright,
                false_positive=fp, false_negative=fn, reset_s=reset,
                camera_mode=mode, presence_us=presence_us, read_us=read_us,
                pressure_scale=pressure_scale, stray=stray, qe_scale=qe_scale,
                presence_threshold=presence_threshold, read_threshold=read_threshold,
                multi_occupancy=multiple, single_occupancy=single, presence_false=empty,
                residual_collisions=residual, residual_crossings_hz=source["residual_crossings_hz"],
                recool_ms=recool_ms, clearance_ms=clearance_ms, collision_scale=collision_scale,
                presence_bright=report, presence_loss=heat, read_escape=read_heat,
                collection=2*local.efficiency(p), photons=photons)
