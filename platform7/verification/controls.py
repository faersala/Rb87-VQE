"""Controls only. Never modify selection or locked trajectories."""
import argparse
from pathlib import Path
import numpy as np
from .io import read,dump
from .study import evaluate,create


def alter(cfg, *, hw=None, chem=None, **changes):
    return dict(chem=cfg["chem"] | (chem or {}),hw=cfg["hw"] | (hw or {}),
                method=cfg["method"] | changes)


def variants(name,cfg):
    yield "chosen",cfg
    for tag,options in (("ideal_exact",dict(ideal=True,exact=True)),
                        ("ideal_shots",dict(ideal=True)),("bare",dict(mode="bare")),
                        ("readout",dict(mode="readout")),("distill",dict(mode="distill")),
                        ("uniform",dict(allocation="equal")),("spsa",dict(optimizer="spsa")),
                        ("ungrouped",dict(grouped=False,mode="readout")),
                        ("initial",dict(train=0)),("single_sweep",dict(sweeps=1))):
        yield tag,alter(cfg,**options)
    for ansatz in ["hf","product","pair","deep"]:
        for ideal in (False,True):
            yield ansatz+("_ideal" if ideal else ""),alter(
                cfg,ansatz=ansatz,mode="readout",ideal=ideal,exact=ideal,orbitals=False)
    yield "parity",alter(cfg,ansatz="pair",mode="readout",chem=dict(mapping="parity"))
    yield "fixed",alter(cfg,orbitals=False)
    yield "unreduced",alter(cfg,ansatz="pair")
    if name=="LiH":
        yield "long_ideal",alter(cfg,sweeps=20,ideal=True,exact=True)
        yield "eight",alter(cfg,chem=dict(active=4),sweeps=3)


def sensitivity(cfg):
    for item in ("motion","loading","cz","readout","init","raman"):
        yield "no_"+item,alter(cfg,hw=dict(ablate=item))
    for k,values in dict(echo_t2_s=[.01,.1,.5],pressure_scale=[2.],qe_scale=[.9],
                         cz_noise=[2.],noise=[2.],fault=['mixed','empty']).items():
        for v in values:
            yield k+"_"+str(v),alter(cfg,hw={k:v})


def timed(name,r,cfg,b):
    # Reserve 20% of an expected serial budget for retry dispersion.
    # Fail if actual modeled time overruns. Never reroll seeds.
    _,hw=create(name,r,cfg)
    count=int(.80*(b-1)/(hw["load_s"]/hw["declared"]+hw["read_s"]+.01))
    train=count*2//5
    return alter(cfg,sweeps=1,train=train,final=count-train)


def study(folder,name):
    out=folder/("controls-"+name)
    lock=read(folder/name/"lock.json")
    cfg=lock["selection"]["config"]
    rows=[]
    def measure(tag,c,r,seed=7103100,budget=None):
        i=len(rows)
        row=evaluate(out/f"{i:03d}.json.gz",name,r,c,seed,tag,i,budget=budget)
        if budget is not None and row["seconds"]>budget:
            raise ArithmeticError("budget overrun, count as missing")
        rows.append(row)
        dump(out/"index.json",rows)
        print(name,tag,r,row["abs_mha"],row["fidelity"],flush=True)
    for j,r in enumerate((.74,2.6) if name=="H2" else (1.60,3.30)):
        for tag,candidate in variants(name,cfg):
            measure(tag,candidate,r,7103100+j)
        if not j:
            for tag,candidate in sensitivity(cfg):
                measure(tag,candidate,r)
            for b in (60,600,3600,86400):
                for k in range(5):
                    measure("timed",timed(name,r,cfg,b),r,7103100+10*b+k,b)
    # Independent ideal diagnostic for every geometry, after the physical run.
    for point in lock["grid"]:
        for mode in ("analytic","finite"):
            measure("curve_"+mode,alter(cfg,ideal=True,exact=mode=="analytic"),
                    point["r"],int(np.random.SeedSequence([71031,point['id'],1]).generate_state(1)[0]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("action",choices=["H2","LiH","join"])
    a=p.parse_args()
    if a.action=="join":
        dump(a.folder/"controls.json",sum([read(a.folder/f"controls-{n}/index.json")
                                          for n in ("H2","LiH")],[]))
    else:
        study(a.folder,a.action)
