"""Offline numerical checks on per-configuration limits and shot noise."""
import sys
from pathlib import Path
from math import ceil,comb,exp,pi
from statistics import mean
import numpy as np

from .. import physics
from .io import read,dump
from .audit import match


def check_design(profile):
    h=physics.build(6,profile)
    c,t,_,pump,_=physics.operating_point(h)
    n=h["nqubits"]
    p=h["site_declared"]
    d=sum(comb(h['atoms'],j)*p**j*(1-p)**(h["atoms"]-j) for j in range(n,h["atoms"]+1))
    sorter=h["layout"]["sort"]
    launch=(1-(1-d)**16)*(h["site_ready"]/p*sorter["capture"]*
                            exp(-sorter["duration_s"]/h["lifetime_s"]))**n
    match(d,h["declared"])
    match(launch,(1-(1-d)**16)*h["ready"]/d)
    g,_=physics._gram(t,h["depth_k"],h["spacing_m"],h["rise_s"],h["cz_noise"],h["local_spots"])
    # Independent Haar integration over populations, including trace loss.
    rng=np.random.default_rng(71039)
    z=np.array([1,1,1,-1])
    q=rng.dirichlet(np.ones(4),100000)*z
    scores=np.sum((q@g.real)*q,axis=1)
    f=float(((np.trace(g)+z@g@z)/20).real)
    if abs(scores.mean()-f)>6*scores.std()/np.sqrt(len(q)):
        raise ArithmeticError("CZ integration")
    echo=physics._drive(pi,c,t,h['noise'],h['simple_echo'])[1]
    closing=physics._drive(pi,c,t,h['noise'],False)[1]
    fastest=min(v["duration_s"] for v in h["layout"]["edges"].values())
    capture=max(v["capture"] for v in h["layout"]["edges"].values())
    # Pair topology has six CZs, at least two passages for each pair.
    # Each site is incident on >=1 edge, so the frame closure acts on all six.
    factors=dict(launch=launch,pump=pump**n,echo=echo**(2*n*6),frame=closing**(2*n),
                 cz=max(g.diagonal().real)**6,motion=capture**24,
                 background=exp(-n*12*fastest/h["lifetime_s"]))
    bound=float(np.prod(list(factors.values())))
    return dict(profile=profile,cz_haar=f,cz_integral=float(scores.mean()),
                cz_integral_se=float(scores.std()/np.sqrt(len(q))),factors=factors,
                upper_bound=bound)


def summary(folder,name,controls):
    rows=read(folder/name/'points.json')
    stat={}
    for mode in ("curve_analytic","curve_finite"):
        rs=[r for r in controls if r["tag"]==mode and r["name"]==name]
        if [r['r'] for r in rs]!=[r['r'] for r in rows]:
            raise ArithmeticError("control grid")
        stat[mode]=mean(r['abs_mha'] for r in rs)
    for a,b in (("hf","fci"),("ideal_at_theta","fci"),("noisy_at_theta","ideal_at_theta"),
                ("infinite_at_theta","noisy_at_theta"),("infinite_at_theta","fci"),
                ("energy","infinite_at_theta"),("raw_energy","fci"),("readout_energy","fci")):
        diff=[1000*(r[a]-r[b]) for r in rows]
        stat[a+"-"+b]=dict(signed=mean(diff),absolute=mean(map(abs,diff)))
    stat["npt_min"]=min(min(r['negative_cuts']) for r in rows)
    stat["max_replay_mha"]=max(r["replay_mha"] for r in rows)
    stat["load_fraction"]=sum(r['loads'] for r in rows)*read(
        folder/name/"raw/00.json.gz")["hardware"]["load_s"]/sum(r["seconds"] for r in rows)
    extrapolate=[]
    for r in rows:
        bias=1000*abs(r["infinite_at_theta"]-r["fci"])
        target=1.6-bias
        count=ceil(r["final_shots"]*(1.96*1000*r["se"]/target)**2) if target>0 else None
        extrapolate.append(dict(id=r["id"],r=r["r"],bias_mha=bias,final_for_95=count,
            within_budget=bool(count and count<=r["final_shots"]),
            total_days=(r["training_shots"]+count)*r['seconds']/r['shots']/86400 if count else None))
    stat["shot_scaling"]=extrapolate
    return stat


def main(folder):
    controls=read(folder/"controls.json")
    data=dict(designs=[check_design(p) for p in ("nominal","quiet","compact","fast")],
              H2=summary(folder,"H2",controls),LiH=summary(folder,"LiH",controls))
    dump(folder/"bounds.json",data)


if __name__=="__main__":
    main(Path(sys.argv[1]))
