"""Bind one fixed Rb dataset to measured or requested R1 hardware and a sequence."""
import json
from pathlib import Path
from math import pi, sqrt
from atoms import rubidium
from hardware import apparatus
from hardware.limits import validate

ROOT = Path(__file__).resolve().parents[1]


def pick(group, keys):
    return {k:group[k] for k in keys.split()}


def build(choice=None, *, equipment=None, sequence=None):
    a = rubidium()
    h, m = equipment if equipment is not None else apparatus()
    p = sequence if sequence is not None else json.loads((ROOT/"protocols/batch.json").read_text())
    select = p["baseline"] if choice is None else choice
    budget = validate(a, h, m, p, select)
    o, cal, seq, num = h["optics"], h["calibrated_targets"], p["sequence"], p["numerics"]
    cold = dict(species=a["isotope"], trap=h["trap"], source=h["vacuum"], numerics=num,
                constants=pick(a, "mass_kg D1_m D2_m D1_Hz D2_Hz") | {"trap_m":o["trap_m"]},
                **pick(p, "mot gm pgc"))
    movement = h["transport"] | dict(species=a["isotope"], wavelength_m=o["trap_m"],
                                     mass_kg=a["mass_kg"], gravity_axis="z",
                                     max_step_rad=num["max_step_rad"])
    local = p["local"] | h["detector"] | pick(cal, "field_rms fractional_rabi phase dls_hz doppler_angle")
    local.update(mass=a["mass_kg"], d1=a["D1_Hz"], d2=a["D2_Hz"], lambda2=a["D2_m"],
                 hfs=a["hfs_hz"], excited=a["excited_hz"], quadratic=a["quadratic_hz_T2"],
                 na=o["na"], detector_count=select["detectors"], pixels=25,
                 roi_radius=5*o["pixel_m"]/(sqrt(pi)*o["magnification"]),
                 exposure=select["read_us"]*1e-6, raman_m=h["lasers_nm"]["raman"]*1e-9,
                 **pick(num, "trials windows"))
    cz = p["cz"] | pick(a, "hfs_hz intermediate_s rydberg_s") | pick(cal, "ramsey_dark_s ramsey_blue_s ramsey_ir_s")
    # Long diagonal to the gate; the two readout points are aligned with their storage columns.
    dx = (seq["target_cols"]-1)*seq["pitch_m"]/2 + cz["spacing_m"]/2
    dy = (seq["target_rows"]-1)*seq["pitch_m"]/2 + seq["gate_y_m"]
    execution = seq | dict(side=select["side"], lanes=h["limits"]["lanes"],
                           feedback_s=h["limits"]["feedback_s"], rise_s=cal["rise_s"],
                           echo_t2_s=cal["echo_t2_s"], distance_m=seq["step_m"],
                           duration_s=seq["step_s"], gate_path_m=(dx*dx+dy*dy)**.5,
                           ir_m=h["lasers_nm"]["ir"]*1e-9, blue_m=h["lasers_nm"]["blue"]*1e-9,
                           **pick(num, "transport_per_seed gate_pairs_per_seed arrays_per_seed"))
    return dict(choice=select, budget=budget, fold_diagnostic_s=h["limits"]["fold_diagnostic_s"], cold=cold, motion=movement,
                local=local, presence=local | {"exposure":select["presence_us"]*1e-6},
                cz=cz, pulse=p["pulse"], execution=execution)
