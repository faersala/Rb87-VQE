"""Analytical envelope checks. This validates engineering assumptions, not real parts."""
from math import pi, sqrt, tau, hypot
from scipy.constants import c, k, hbar, mu_0, atomic_mass


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def molecular_speed(m, mass, temperature, pump):
    """Series resistance estimate using a short-tube interpolation for each part."""
    f = m["pump"]
    v = sqrt(8*k*temperature/(pi*mass))
    inv = 1/pump
    for d, length in [(f["neck_id_mm"], f["neck_total_mm"]),
                      (f["neck_id_mm"], f["flare_length_mm"]),
                      (f["bore_mm"], f["straight_mm"])]:
        inv += (1+.75*length/d)*16/(pi*(d*.001)**2*v)
    return 1/inv


def coils(m, h, p):
    power, record = 0., {}
    duty = p["mot"]["mot_s"]/(p["mot"]["mot_s"] + p["gm"]["load_s"] + p["pgc"]["pgc_s"])
    require(0 < duty <= h["max_mot_duty"], "MOT duty limit")
    for name in ("bias", "mot"):
        n = m[name+"_turns"]
        r = 1.e-3*m[name+"_radius_mm"]
        z = .0005*m[name+"_separation_mm"]
        if name == "bias":
            coefficient = mu_0*n*r*r/(r*r+z*z)**1.5
            current = p["local"]["bias"]/coefficient
        else:
            coefficient = 3*mu_0*n*r*r*z/(r*r+z*z)**2.5
            current = p["mot"]["gradient_T_m"]/coefficient
        copper = h[name+"_copper_mm2"]
        require(n*copper < .7*m[name+"_winding_mm"]**2, "winding fill")
        require(0 < current <= h[name+"_max_A"], name+" coil drive")
        resistance = 1.72e-8*tau*r*2*n/(copper*1.e-6)
        record[name+"_A"] = current
        record[name+"_W"] = resistance*current**2
        power += (duty if name == "mot" else 1-duty)*record[name+"_W"]
    require(power <= h["max_avg_W"], "coil heat budget")
    return record | dict(duty=duty, cold_mean_W=power)


def trap(atom, wavelength, radial, axial):
    """Linear polarization D-line approximation, cyclic inputs converted to rad/s."""
    waist = wavelength*radial/(sqrt(2)*pi*axial)
    depth = atom["mass_kg"]*(tau*radial*waist)**2/4
    light, scattering = 0., 0.
    for name, weight in (("D1",1), ("D2",2)):
        w = tau*c/atom[name+"_m"]
        gamma = tau*atom[name+"_Hz"]
        ratio = gamma/(w-tau*c/wavelength)
        prefactor = pi*c*c*weight/(2*w**3)
        light += prefactor*ratio
        scattering += prefactor*ratio**2/hbar
    require(light > 0, "red trap required")
    intensity = depth/light
    return dict(waist_m=waist, depth_K=depth/k, power_W=intensity*pi*waist**2/2,
                peak_scattering_s_inv=intensity*scattering, effective_na=wavelength/(pi*waist))


def validate(a, h, m, p, choice):
    """Reject incompatible designs before science or candidate ranking."""
    o, lim, seq = h["optics"], h["limits"], p["sequence"]
    l = h["lasers_nm"]
    n, ports = choice["side"], choice["detectors"]
    require(a["isotope"] == m["species"] == "87Rb", "R1 requires 87Rb")
    require(p["mode"] == "batch" and h["single_cell"] and not h["independent_reservoir"],
            "no isolated continuous supply on R1")
    require(isinstance(n,int) and max(seq["target_cols"],seq["target_rows"]) <= n
            and n*n <= lim["site_capacity"], "trap capacity")
    require(n % 2 == 0 and seq["target_rows"] % 2 == seq["target_cols"] % 2 == 0,
            "incompatible target parity")
    require(lim["lanes"] == 2, "requires two synchronous mobile traps")
    require(lim["parking_traps"] >= 4, "two gate and two readout wells")
    require(lim["fold_diagnostic_s"] >= 0, "negative fold time")
    require(ports in (1,2) and ports <= o["camera_count"], "camera count")
    for name in ("read_us","presence_us"):
        lo, hi = lim["exposure_s"]
        require(lo <= choice[name]*1.e-6 <= hi, "exposure budget")
    require(seq["pitch_m"] >= lim["minimum_pitch_m"], "site pitch")
    require(o["roi_side"]**2/o["read_pixel_rate_s"] <= h["detector"]["controller"],
            "camera throughput")
    require(o["pixel_m"]*o["roi_side"]/o["magnification"] >= m["field_mm"]*.001,
            "camera field coverage")
    require(len(m["sources"]) >= len(l) == 6, "laser bank")
    require(all(0 < h["detector"][k] <= 1 for k in ("qe","transmission")), "detector efficiency")
    require(0 < p["pulse"]["control"][1] <= 1, "pulse exceeds calibrated blue field")
    require(p["cz"]["spacing_m"] == 1.73e-6 and p["cz"]["blockade_hz"] == 950e6,
            "R1 must recalibrate the blockade when changing separation")
    require(abs(l["cooling"]*1.e-9-a["D2_m"]) < .005e-9 and
            abs(l["gm"]*1.e-9-a["D1_m"]) < .005e-9, "wrong D line")
    require(abs(c/a["D1_m"]-c/(l["raman"]*1.e-9)-p["local"]["detuning"]) < 5e9,
            "Raman offset outside nominal tuning band")
    ram = m["raman"]
    require(ram["shared_port"] == "+Z MOT" and ram["polarizations"] == ["x","y"]
            and ram["crossing_rad"] == h["calibrated_targets"]["doppler_angle"]
            and ram["wavelength_nm"] == l["raman"], "Raman geometry and quantization axis")
    require(l["blue"] == 420 and l["ir"] == 1015, "unsupported Rydberg path")
    require(0 < o["static_share"] < 1 and 0 < o["static_efficiency"] <= 1
            and 0 < o["mobile_efficiency"] <= 1, "invalid throughput")
    require(0 < seq["step_m"] <= lim["scan_radius_m"] and seq["step_s"] > 0 and
            seq["gate_move_s"] > 0, "invalid move")
    require(seq["gate_y_m"] > (n-1)*seq["pitch_m"]/2 and
            seq["read_y_m"] < -(n-1)*seq["pitch_m"]/2, "zones overlap")
    require(abs(l["tweezers"]*1.e-9-o["trap_m"]) < 1.e-15, "trap wavelength mismatch")
    for band in ("aod_pass_nm","slm_pass_nm"):
        low, high = o[band]
        require(low <= l["tweezers"] <= high, band)
    for path, names in [("top", ("cooling","ir","gm","raman")), ("bottom", ("cooling","gm","blue","tweezers"))]:
        for name in names:
            require(any(low <= l[name] <= high for low,high in o[path+"_pass_nm"]),
                    f"{path} coating / {name}")
    na = o["na"]
    require(0 < na <= m["na"] < 1, "objective rating")
    aperture = 2*m["wd_mm"]*na/sqrt(1-na*na)+m["field_mm"]
    require(m["clear_mm"] >= aperture, "clipped pupil")
    require(m["wd_mm"] > m["half_gap_mm"]+m["glass_mm"], "cell/objective interference")
    require(2.e3*p["mot"]["beam_radius_m"] <= m["horizontal_mot_diameter_mm"]
            < 2*m["half_gap_mm"], "MOT side access")
    radius = max((n-1)*seq["pitch_m"]/sqrt(2),hypot(seq["gate_y_m"],p["cz"]["spacing_m"]/2),
                 hypot(seq["read_y_m"],seq["pitch_m"]/2))
    require(radius <= min(lim["scan_radius_m"],m["field_mm"]*.0005), "zone outside field")
    t = trap(a, o["trap_m"], h["trap"]["radial_Hz"], h["trap"]["axial_Hz"])
    require(t["effective_na"] <= na and t["depth_K"] <= lim["max_depth_K"], "trap optics")
    static = o["trap_W"]*o["static_share"]*o["static_efficiency"]
    mobile = o["trap_W"]*(1-o["static_share"])*o["mobile_efficiency"]
    need = t["power_W"]*o["trap_margin"]
    extra = need*(lim["lanes"] + lim["parking_traps"])
    require(static >= need*n*n and mobile >= extra, "trap power")
    require(0 < p["local"]["rabi"] <= lim["rabi_hz"] and
            p["local"]["bias"] <= lim["field_T"], "local control limits")
    require(abs(p["field_reference_T"]-p["local"]["bias"]) < 1.e-10, "recalibrate Zeeman splitting")
    for key in ("blue_hz", "ir_hz"):
        require(0 < p["cz"][key] <= lim[key], "CZ drive limit")
    vac = h["vacuum"]
    speed = {}
    for name, key, mass in [("Rb","pump_m3_s",a["mass_kg"]),
                            ("H2","H2_pump_m3_s",2.016*atomic_mass)]:
        speed[name] = molecular_speed(m, mass, vac["room_K"], h["nominal_pump_m3_s"])
        require(0 < vac[key] <= speed[name], "unavailable effective pumping speed "+name)
    return dict(required_diameter_mm=aperture, field_radius_m=radius, trap=t,
                static_W=static, static_required_W=need*n*n, mobile_W=mobile,
                mobile_required_W=extra, speed_m3_s=speed,
                coils=coils(m, h["coils"], p),
                outstanding=["objective prescription and coatings", "power to Rabi calibration",
                             "measured pumping and pressure", "thermal and electrical testing",
                             "two-camera noise and latency", "cross-talk and full ray trace"])
