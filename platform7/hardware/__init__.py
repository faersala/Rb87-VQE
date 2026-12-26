"""Conditionally qualified Rb-C1 focal-plane designs. SI, except labelled keys."""
from copy import deepcopy
from functools import lru_cache
import json
from math import ceil, exp, hypot, isfinite, pi

from scipy.stats import binom

from platform6.atomhardware import _inputs, _camera, build as single_site
from .motion import DEST, ENVELOPE

# Separate optical working points. Keep nominal Rb-C1 coils and peak trap depth.
# Local sites have a dedicated blue beam between each neighbouring storage cell.
# profile: extra donors, presence us/cut, read us/cut, PGC ms, edge ns, local, simple echo
PROFILES = {
    "nominal": (0, 130, 5, 195, 7, 5, 9, False, False),
    "fast": (2, 110, 6, 210, 5, 3, 9, True, False),
    "compact": (2, 110, 6, 195, 5, 3, 9, True, True),
    "quiet": (2, 125, 6, 225, 6, 10, 12, False, False),
}
ORDER = {2: [0, 1], 4: [2, 0, 1, 3], 6: [4, 1, 0, 2, 3, 5],
         8: [5, 1, 4, 0, 2, 6, 3, 7]}


def _require(condition, why):
    if not condition:
        raise ValueError(why)


def _track(distance, floor, table):
    for idx, (bound, us) in enumerate(ENVELOPE):
        if bound >= distance and us >= floor:
            row = table[idx]
            _require(abs(row["duration_s"]*1e6-us) < 1.e-6 and
                     abs(row["distance_m"]*1.e6-bound) < 1.e-6, "motion table drift")
            # Statistical floor even if there were no observed escapes.
            cap = 1-(row["escaped"]+.5)/(row["n"]+1)
            return dict(distance_um=distance, bound_um=bound, duration_s=row["duration_s"],
                        capture=cap, heating_k=max(0., row["heating_K"]))
    raise ValueError("move outside calibrated envelope")


def _layout(n, donors, local, cal, cat):
    table = json.loads(DEST.read_text())
    load = [(i-(donors-1)/2)*7 for i in range(donors)]
    home = [(ORDER[n].index(i)-(n-1)/2)*16 for i in range(n)]
    # Assign camera-bright donors in sorted order. Bound all possible choices.
    span = max(abs(load[j]-x) for i, x in enumerate(sorted(home))
               for j in (i, donors-n+i))
    sort = _track(span, 180, table)
    edges = {}
    for i, x in enumerate(home):
        for j, y in enumerate(home[:i]):
            lo, hi = sorted([x, y])
            midpoint = (lo+hi)/2
            cx = 16*round(midpoint/16) if local else 0.
            cy = 0. if local and hi-lo == 16 else -28.
            dx = max(cx-lo, hi-cx)-cal["spacing_m"]*5e5
            length = hypot(dx,cy)
            # Each trajectory is a straight segment with a smooth time profile.
            min_clearance = 16. if not cy else 16*abs(cy)/length
            _require(min_clearance >= 5., "path too close to stationary atom")
            edges[f"{j},{i}"] = _track(length, 110 if local else 400, table) | dict(
                center_um=[cx, cy], min_clearance_um=min_clearance)
    field = hypot(max(abs(x) for x in home+load),28.)*2
    _require(field < min(450., cal["steering"]["aod_span_m"]*1.e6,
                        cat["objective"]["field_um"]), "scan/collection field")
    _require(max(abs(x) for x in home+load) + 3 < cal["cols"]*cal["sample_um"]/2,
             "home site outside camera")
    _require(110.e-6*cal["motion"]["handoff_fraction_each"] >= cal["steering"]["access_s"],
             "acoustic transit")
    # Distinct source, sorter, home, mover and fixed CZ endpoints.
    gate_centers = sorted({tuple(v["center_um"]) for v in edges.values()})
    blue = len({x for x,y in gate_centers})
    spots = len(gate_centers)
    lanes = donors+2*n+2+2*spots
    power = cal["power_W"].copy()
    power["tweezers"] = cal["trap"]["power_W"] * 1.5*lanes/.25 + .05
    power["blue"] *= blue
    power["ir"] *= spots
    # Separate local Raman branches, common clock echo illumination and pumping.
    power["raman"] = 2.
    for laser, w in power.items():
        _require(w <= cat["lasers"][laser]["max_W"], "source overload")
    _require(power["blue"]/blue <= cal["switch"]["limit_W"], "AOM damage limit")
    mover_cards = ceil(2*lanes/cat["awg"]["channels"])
    gate_cards = blue + n + 1  # one I/Q board per blue branch, Raman pixel or common echo
    hubs = ceil(mover_cards/8)+ceil(gate_cards/8)
    _require(hubs <= min(cat["sync"]["clock_ports"], cat["sync"]["trigger_ports"]),
             "clock distribution exhausted")
    return dict(load_x_um=load, home_x_um=home, sort=sort, edges=edges, field_um=field,
                gate_centers_um=[list(p) for p in gate_centers], blue=blue,
                trap_channels=lanes, power_w=power, mover_cards=mover_cards,
                gate_cards=gate_cards, sync_groups=hubs,
                rf_dc_w=(2*lanes+blue)*cat["rf_amp"]["supply_V"]*cat["rf_amp"]["max_current_A"])


@lru_cache(maxsize=96)
def _build(n, profile, noise, cz_noise, echo_t2_s, pressure_scale, qe_scale, ablate, fault):
    _require(type(n) is int and n in ORDER, "qualified widths 2,4,6,8")
    _require(profile in PROFILES, "unknown optical profile")
    _require(ablate in ("", "loading","motion","init","cz","raman","readout"), "unknown diagnostic")
    _require(fault in ("local", "mixed", "empty"), "unknown terminal fault model")
    _require(all(isfinite(v) and 0 <= v <= 10 for v in (noise,cz_noise)), "noise multiplier")
    _require(isfinite(echo_t2_s) and 0 < echo_t2_s <= 1., "unsupported echo input")
    extra, p_us, cut, r_us, r_cut, pgc, edge, local, simple_echo = PROFILES[profile]
    base = single_site(sites=1, presence_us=p_us, presence_threshold=cut, read_us=r_us,
                       read_threshold=r_cut, pressure_scale=pressure_scale, qe_scale=qe_scale,
                       recool_ms=pgc)
    cal, cat = _inputs()
    _require(edge >= cal["switch"]["min_rise_ns"], "blue response")
    donors = 2*n+extra
    layout = _layout(n, donors, local, cal, cat)
    p = base["local"]
    # Large-radius Airy-tail estimate integrated over a circular ROI. Assume
    # all neighbours lit for the background on empty sites. Do not credit any
    # increase in true presence reports with this uncertain extra background.
    def stray(row):
        r = p["roi_radius"]*1.e6
        k = 2*pi*p["na"]/(p["lambda2"]*1.e6)
        return max(sum(2*r*r/(pi*k*(abs(x-y)-r)**3)
                       for x in row if x != y) for y in row)

    def background(halo):
        electron_rate = base["photons"]*base["collection"]*halo/p["exposure"]
        return p["background"]+electron_rate/(2*p["pixels"])

    load_halo = stray(layout["load_x_um"])
    occupancy = p | dict(exposure=p_us*1.e-6, background=background(load_halo))
    vacancy,_ = _camera(occupancy,cut,False)
    unfilled = 1-base["single_occupancy"]-base["multi_occupancy"]
    sd = base["declared"]+unfilled*(vacancy-base["presence_false"])
    # The controller sees occupied reports only. Bright, but lost or multiply
    # occupied, contributes to the declaration probability, never to ready.
    declared = float(binom.sf(n-1,donors,sd))
    site = base["ready"]/sd
    sort = layout["sort"]
    move = sort["capture"] * exp(-sort["duration_s"]/base["lifetime_s"])
    ready = declared*(site*move)**n
    # Addressed detection has state-dependent fluorescence. In the dark state,
    # an incident photon from a bright neighbour is far off resonance (6.8 GHz).
    # Use sum of geometric resonant hits for all-bright worst neighbourhood and
    # bound hyperfine-changing events by the ratio of off-resonant rates.
    home = layout["home_x_um"]
    flux = max(sum(1/(x-y)**2 for x in home if x != y) for y in home)
    hits = base["photons"]*3*(p["lambda2"]*1e6)**2/(8*pi*pi)*flux
    bright_leak = hits/(1+(2*p["excited"]/p["d2"])**2)
    dark_leak = hits/(1+(2*(p["hfs"]-p["excited"])/p["d2"])**2)
    halo = stray(home)
    empty, fp, _, _ = _camera(p | {"background":background(halo)},r_cut,True)
    fn = base["false_negative"]
    # Gas losses during the exposure, not during subsequent detector transfer.
    stay = exp(-base["exposure_s"]/base["lifetime_s"])
    fp = (fp+dark_leak)*stay + empty*(1-stay)
    fn = 1-(1-fn-bright_leak)*stay - empty*(1-stay)
    if ablate == "loading":
        declared = ready = 1.
    if ablate == "readout":
        fp = fn = empty = 0.
    return base | dict(profile=profile, nqubits=n, atoms=donors, layout=layout,
                       noise=noise, cz_noise=cz_noise, echo_t2_s=echo_t2_s, ablate=ablate,
                       fault=fault, local_spots=local, simple_echo=simple_echo,
                       site_ready=base["ready"], site_declared=sd,
                       presence_false=vacancy, load_halo=load_halo, read_spacing_m=16.e-6,
                       declared=declared, ready=ready,
                       # Fixed slot, including rejected rounds. No speculative retries.
                       load_s=base["load_s"]+sort["duration_s"], rise_s=edge*1.e-9,
                       temperature_k=base["temperature_k"]+sort["heating_k"]/3,
                       false_positive=fp, false_negative=fn, empty_bright=empty,
                       resonant_hits=hits, halo=halo)


def build(nqubits, profile="nominal", *, noise=1., cz_noise=1., echo_t2_s=1.,
          pressure_scale=1., qe_scale=1., ablate="", fault="local"):
    """Return calculated operating point. Callers never supply gate fidelities."""
    return deepcopy(_build(nqubits,profile,noise,cz_noise,echo_t2_s,pressure_scale,qe_scale,ablate,fault))
