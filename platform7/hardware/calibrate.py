"""Engineering audit only. No molecular Hamiltonian, geometry or target energy."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from math import exp, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import binom

from platform5.physics import cooling, local, transport
from platform6.atomhardware import _inputs, release
from platform6.physics import raman, rydberg
from ..physics import build, operating_point, prepare, _drive, _gram
from ..vqe.circuit import compile_gates
from .motion import DEST


FILE = Path(__file__).with_name("diagnostics.json")


def cz_metrics(g):
    v = np.array([1,1,1,-1])
    return dict(fidelity=float((v@g@v+np.trace(g)).real/20),
                mean_survival=float(np.trace(g).real/4),
                population_retained=g.diagonal().real.tolist(),
                residual_phase_rad=np.angle(v*g[:,0]).tolist())


def native(hw):
    controls,t,z,w,pump = operating_point(hw)
    single = {}
    for angle,name in [(pi/2,"half"), (pi,"pi"), (pi,"bb1_pi")]:
        m,kept,duration = _drive(angle,controls,t,hw["noise"],name!="bb1_pi")
        target = raman.rotation(angle)
        f = kept*(3+np.trace(target.T@m))/6
        single[name] = dict(fidelity=float(f),survival=kept,duration_s=duration)
    g,dt = _gram(t,hw["depth_k"],hw["spacing_m"],hw["rise_s"],hw["cz_noise"],hw["local_spots"])
    return dict(pump_s=pump,clock_weight=float(w),pump_z=float(z),gate_temp_k=t,
                single=single,cz=cz_metrics(g)|dict(seconds=dt))


def probe(n,profile,**kw):
    hw = build(n,profile,**kw)
    angles = [.31,-.27,.10][:n//2-1]
    gates = compile_gates(n,angles)
    rho,keep,log = prepare(gates,hw)
    target,_,_ = prepare(gates,hw,ideal=True)
    overlap = float(np.trace(rho@target).real)
    launch = (1-(1-hw["declared"])**16)*hw["ready"]/hw["declared"]
    subset = ("profile","nqubits","atoms","ready","declared","read_s","load_s","presence_us",
              "presence_threshold","read_us","read_threshold","recool_ms","rise_s","false_positive",
              "false_negative","presence_false","presence_loss","read_escape","temperature_k",
              "lifetime_s","depth_k","scatter_hz","halo","load_halo","resonant_hits")
    return dict(operating_point={k:hw[k] for k in subset},pulse=native(hw),angles=angles,
                resources=log,parameters=kw,conditional_projection=overlap,survival=keep,
                score=launch*keep*overlap,launch=launch)


def depth_scan(scale):
    """Independent trap-depth screen, at fixed waist, GM laser and camera settings."""
    cal,_ = _inputs()
    hw = build(6,"fast")
    cfg = deepcopy(cal["cold"])
    for key in ("axial_Hz","radial_Hz"):
        cfg["trap"][key] *= sqrt(scale)
    recoil = local.recoil_kelvin(hw["local"])
    source = cooling.solve(cal["seed"],cfg)
    scatter = scale*cal["trap"]["peak_scattering_s_inv"]
    src = release(cfg,source,.055,scatter,recoil)
    temp,depth = src["temp_K"],src["depth_K"]
    def escape(exposure):
        p = hw["local"] | dict(trials=32768,exposure=exposure*1e-6)
        _,lost = local.scatter(p,np.random.default_rng(720702),temp,depth,recoil,"present")
        return (int(lost.sum())+.5)/(len(lost)+1)
    lost,read_loss = escape(hw["presence_us"]),escape(hw["read_us"])
    sort = transport.solve(720703,src | {"temp_K":16e-6},cal["motion"],60e-6,400e-6,4096)
    p = src["occupation"]
    d = p[0]*hw["presence_false"]+p[1]*hw["presence_bright"]+sum(p[2:])
    dwell = hw["presence_s"]
    correct = p[1]*max(0.,hw["presence_bright"]-lost)
    correct *= exp(-(dwell+sort["duration_s"])/src["lifetime_s"]-
                   src["residual_crossings_hz"]*(src["pgc_s"]+dwell))
    correct *= 1-(sort["escaped"]+.5)/(sort["n"]+1)
    launch = binom.sf(5,14,d)*(correct/d)**6
    # Hold the probe schedule fixed. Propagate the measured shift of initial
    # temperature plus re-cooling, transport heating and pumping to gate stats.
    h = hw | dict(depth_k=depth,scatter_hz=scatter,temperature_k=hw["temperature_k"]+
                  temp-cal["source"]["temp_K"]+(sort["heating_K"]-hw["layout"]["sort"]["heating_k"])/3)
    return dict(scale=scale,depth_k=depth,power_w=scale*cal["trap"]["power_W"],
                single_occupancy=p[1],presence_escape=lost,read_escape=read_loss,
                sort_escapes=sort["escaped"],ready=float(launch),pulse=native(h))


def independent_cz(hw):
    temp = operating_point(hw)[1]
    args = (temp,hw["depth_k"],hw["spacing_m"],hw["rise_s"],hw["cz_noise"])
    uncorrected,_ = _gram(*args,False)
    corrected,_ = _gram(*args,True)
    z = np.exp(1j*np.angle(corrected[1,0]/uncorrected[1,0]))
    u = np.array([1,z,z,z*z])
    check,_ = rydberg.cz_channel(*args,512,720711)
    return dict(draws=512,seed=720711,phase_rad=float(np.angle(z)),before=cz_metrics(check),
                after=cz_metrics(check*np.outer(u,u.conj())))


def audit():
    hw = build(6,"fast")
    cal,cat = _inputs()
    # A single syndrome extraction, with only the first round of a rotated d=3
    # surface code. Six logical blocks, 9 data + 8 syndrome sites per block.
    qec = dict(sites=6*(9+8),parity_entanglers=6*(4*4+4*2),
               row_span_um=16*(6*17-1),field_limit_um=min(450,cat["objective"]["field_um"]),
               independent_launch_precision_bound=(hw["site_ready"]/hw["site_declared"])**102)
    return dict(source_seed=cal["seed"],motion_sha256=sha256(DEST.read_bytes()).hexdigest(),
                coefficients_sha256=cal["hashes"],calibration=hw,
                profiles=[probe(n,p) for n,p in [(4,"fast"),(6,"fast"),(8,"fast"),
                                                (6,"nominal"),(6,"compact"),(6,"quiet")]],
                stress=[probe(6,"fast",**case) for case in (
                    dict(echo_t2_s=.10),dict(echo_t2_s=.020),dict(pressure_scale=4.),
                    dict(qe_scale=.80),dict(noise=2.),dict(cz_noise=2.),
                    dict(echo_t2_s=.10,pressure_scale=4.,qe_scale=.80,noise=2.,cz_noise=2.))],
                ablations={name:probe(6,"fast",ablate=name) for name in
                           ("loading","init","motion","cz","raman")},
                trap_screen=[depth_scan(f) for f in (.70,.85,1.)],
                cz_check=independent_cz(hw),syndrome_floor=qec)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    opt = p.parse_args()
    data = json.dumps(audit(),indent=2,allow_nan=False,sort_keys=True)+"\n"
    if opt.write:
        FILE.write_text(data)
    elif FILE.read_text() != data:
        raise SystemExit("diagnostics.json drift")
    print("diagnostics.json OK")


if __name__ == "__main__":
    main()
