"""Rb catalog checks. Optical powers are before the optical train, in W."""
from pathlib import Path
import csv
import json
import math
from hardware.limits import require

HERE = Path(__file__).resolve().parent


def catalog():
    # Never take the ceilings from a candidate, a search grid or a checkpoint.
    return json.loads((HERE/"catalog.json").read_text())


def verify_sources():
    sources = json.loads((HERE/"sources.json").read_text())["sources"]
    c = catalog()
    parts = [*c["lasers"].values(), *(v for k,v in c.items()
             if k not in ("lasers","version","integration"))]
    for part in parts:
        links = part.get("sources") or [part["source"]]
        for link in links:
            entry = sources[link]
            require(entry["url"].startswith("https://") and entry["locator"] and
                    len(entry["sha256"]) == 64 and int(entry["sha256"], 16) > 0,
                    "catalog reference missing or invalid")
    return len(sources)


def positive(value, name):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0,
            f"invalid {name}")
    return value


def wavelength(nm, part):
    low, high = part["band_nm"]
    require(low <= nm <= high, f"{nm} nm outside component band")


def lasers(wavelengths, power):
    ratings = catalog()["lasers"]
    require(set(power) == set(wavelengths) == set(ratings), "incomplete laser bank")
    for name, entry in ratings.items():
        require(wavelengths[name] == entry["nm"], f"{name} wavelength not qualified")
        require(positive(power[name], name) <= entry["max_W"], f"{name} source power")


def fixed_powers():
    # Shared cooling and Raman beams use one upstream source per group.
    result, shares = {}, {}
    with (HERE.parent/"optics.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = {"L01":"cooling", "L02":"gm", "L03":"raman"}.get(row["组号"])
            if key:
                power = positive(float(row["原光源预算_W"]), key)
                share = positive(float(row["分配份额"]), "source fraction")
                shares[key] = shares.get(key, 0) + share
                require(shares[key] <= 1., "source split exceeds available power")
                require(result.setdefault(key, power) == power, "inconsistent source split")
    return result


def objective(na, field_um, wd_mm):
    lens = catalog()["objective"]
    require(positive(na, "NA") <= lens["NA"], "objective NA for this field and band")
    # Sine-condition pupil at the objective differs from the vacuum window.
    require(2*lens["efl_mm"]*na <= lens["aperture_mm"], "objective pupil")
    require(positive(field_um, "field") <= lens["field_um"], "objective field")
    require(positive(wd_mm, "working distance") <= lens["vacuum_mm"], "objective clearance")


def camera(rms, rows, exposures_us):
    """Fastest compatible global-reset CoaXPress mode common to both frames.

    The probe pulse is externally gated. Only the reset/read cycle is rounded to
    line ticks. The simulated exposure is the optical pulse, never counted twice.
    """
    cap = catalog()
    sensor, opt = cap["camera"], cap["integration"]
    positive(rms, "RMS")
    require(type(rows) is int and 0 < rows <= min(sensor["sensor_px"])
            and rows % sensor["step_px"] == 0, "camera ROI")
    require(set(exposures_us) == {"read","presence"}, "missing exposure")
    for value in exposures_us.values():
        require(positive(value, "exposure") <= sensor["max_exposure_s"]*1e6, "camera exposure")
    mode = next((m for m in sensor["modes"] if rms >= m["rms_e"]
                 and min(exposures_us.values()) >= m["min_us"]), None)
    require(mode is not None, "incompatible camera RMS and exposure")
    h = mode["line_us"]
    delays = {}
    frames = {}
    for name, exposure in exposures_us.items():
        ticks = math.ceil(exposure/h)
        frame = (rows//2 + 5 + ticks + 3)*h
        frames[name] = frame
        delays[name] = (frame - exposure + opt["trigger_guard_lines"]*h
                        + opt["extra_processing_us"])*1e-6
    return dict(mode=mode["name"], rows=rows, line_us=h, rms_e=rms,
                qe=min(sensor["peak_qe"], sensor["qe_780_estimate"]),
                magnification=sensor["pixel_um"]/opt["sample_pixel_um"],
                frame_us=frames, controller_s=delays)


def driver(amperes, volts, watts):
    for name, (a,v,w) in catalog()["drivers"]["ratings_A_V_W"].items():
        if (positive(amperes,"A") <= a and positive(volts,"V") <= v
                and max(positive(watts,"W"), amperes*volts) <= w):
            return name
    raise ValueError("no simultaneous current, voltage and power rating")


def steering(nm, waist_m, field_m, lanes, move_s, static_W):
    """Necessary conditions for a static hologram and independent crossed AODs."""
    cap = catalog()
    slm, aod, awg, opt = (cap[k] for k in ("slm","aod","awg","integration"))
    wavelength(nm, slm)
    wavelength(nm, aod)
    positive(waist_m,"waist")
    positive(field_m,"scan field")
    require(type(lanes) is int and lanes > 0, "invalid independent channels")
    require(positive(static_W,"SLM power") <= slm["average_W"], "SLM average power")
    ds = positive(opt["slm_beam_mm"],"SLM input")
    require(ds <= min(slm["pixels"])*slm["pitch_um"]*.001, "SLM aperture")
    # Paraxial Gaussian beam and two pixels per grating period at Nyquist.
    slm_span = math.pi*waist_m*ds*1e3/(2*slm["pitch_um"])
    require(opt["stationary_slm"] and field_m <= slm_span, "SLM field or frame switching")
    da = positive(opt["aod_beam_mm"],"AOD input")
    require(da <= aod["aperture_mm"], "AOD aperture")
    access = da/aod["sound_mm_us"]*1e-6
    require(positive(move_s,"transfer time") >= access, "AOD acoustic access time")
    low, high = aod["rf_MHz"]
    require(0 < low < high <= min(awg["unfiltered_MHz"], awg["sample_Msps"]/2),
            "AWG RF limit")
    bandwidth_span = math.pi/2*waist_m*(high-low)*1e6*access
    scan_span = math.pi*waist_m*da*1e-3/(2*nm*1e-9)*aod["scan_mrad"]*1e-3
    require(field_m <= min(bandwidth_span,scan_span), "AOD scan field")
    outputs = 2*lanes
    return dict(aod_count=outputs, awg_channels=outputs, awg_cards=math.ceil(outputs/awg["channels"]),
                access_s=access,aod_span_m=min(bandwidth_span,scan_span),slm_span_m=slm_span,
                static_W=static_W)


def switching(rise_ns, blue_W, pairs, wavelength_nm, offsets_MHz):
    """One 420 nm modulator per gate position; IR is a steady field."""
    cap = catalog()
    switch, awg = cap["switch"], cap["gate_awg"]
    wavelength(wavelength_nm, switch)
    beam = switch["diameter_mm"]
    minimum = max(switch["edge_ns"], switch["ns_per_mm"]*beam)
    require(positive(rise_ns,"edge") >= minimum, "blue AOM rise time")
    require(type(pairs) is int and pairs >= 1, "blue branch count")
    # Peak intensity of a Gaussian with the specified 1/e² diameter.
    limit = switch["max_W_mm2"] * math.pi * beam**2 / 8
    require(positive(blue_W,"blue power")/pairs <= limit, "blue AOM power density")
    low, high = switch["rf_MHz"]
    center = (low+high)/2
    require(high <= min(awg["unfiltered_MHz"], awg["sample_Msps"]/2), "gate AWG bandwidth")
    require(low <= center + offsets_MHz[0] <= center + offsets_MHz[1] <= high,
            "blue RF excursion")
    return dict(aom_count=pairs, per_branch_W=blue_W/pairs, limit_W=limit,
                min_rise_ns=minimum,offsets_MHz=offsets_MHz,
                gate_awg_cards=math.ceil(pairs/awg["channels"]))


def synchronization(mover_cards, gate_cards):
    """Count independent Star-Hub groups. Do not pool different board types."""
    c = catalog()
    part = c["sync"]
    groups = []
    for count in (mover_cards, gate_cards):
        require(type(count) is int and count > 0, "AWG card count")
        groups.append(math.ceil(count/part["cards_per_hub"]))
    total = sum(groups)
    require(total <= min(part["clock_ports"],part["trigger_ports"]), "clock or trigger fanout")
    lo, hi = part["awg_clock_MHz"]
    require(lo <= part["clock_MHz"] <= hi, "reference clock frequency")
    # At 50 ohms, a sine wave of Vpp has Vpp^2 / 400 watts.
    dbm = 10*math.log10(part["reference_Vpp"]**2/0.4)
    low, high = part["clock_input_dBm"]
    require(low <= dbm <= high, "clock distribution input")
    weakest, strongest = part["clock_output_dBm"]
    loss_min, loss_max = c["integration"]["clock_path_loss_dB"]
    require(0 <= loss_min <= loss_max, "clock path loss")
    vmin, vmax = (math.sqrt(.4*10**(level/10)) for level in
                  (weakest-loss_max, strongest-loss_min))
    low, high = part["awg_sine_Vpp"]
    require(low <= vmin <= vmax <= high, "AWG clock level")
    return dict(mover_groups=groups[0], gate_groups=groups[1], clock_ports=total,
                trigger_ports=total, reference_Vpp=[vmin,vmax])


def rf_amplifiers(axes, pairs, blue_rf_W):
    """Sizing for the booster stage. The AOD's required RF watts await a quote."""
    c = catalog()
    amp = c["rf_amp"]
    low, high = amp["band_MHz"]
    for part in ("aod", "switch"):
        a, b = c[part]["rf_MHz"]
        require(low <= a < b <= high, "RF amplifier bandwidth")
    p1db = 10**((amp["p1dB_dBm"]-30)/10)
    require(positive(blue_rf_W, "RF power") < min(p1db, c["switch"]["rf_exclusive_W"]),
            "RF amplifier or modulator power")
    count = axes+pairs
    return dict(units=count, blue_peak_W=blue_rf_W, compression_design_limit_W=p1db,
                nominal_dc_budget_W=count*amp["supply_V"]*amp["max_current_A"])
