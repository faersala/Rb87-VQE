"""Pre-specified additional real-block estimate from the already paid final shots."""
from pathlib import Path
import sys
from .io import read,dump
from .metrics import summarize
from .audit import projected,match
from .reference import diagonalize
from .. import chemistry
from ..vqe.measure import projected_plan,projected_estimate
import numpy as np


def analyze(folder):
    rows=read(folder/"points.json")
    for row in rows:
        raw=read(folder/f"raw/{row['id']:02d}.json.gz")
        t=raw["result"]
        if t["energy"] is None:
            continue
        h=chemistry.rotate(chemistry.build(row["name"],row["r"],**raw["config"]["chem"]),t["rotation"])
        hw=raw["hardware"]
        n=hw["nqubits"]
        last=t["history"][-1]
        s=last["full_groups"]
        hist=np.array(last["counts"][s:])
        fp,fn=hw["false_positive"],hw["false_negative"]
        plan=projected_plan(h.active,n==2,fp,fn)
        info=projected_estimate(plan,hist,h,distill=True)
        match(info["undistilled_energy"],row["energy"])
        kernel=np.linalg.inv([[1-fp,fn],[fp,1-fn]])
        inverse=np.array([[1.]])
        for _ in range(n):
            inverse=np.kron(inverse,kernel)
        freq=(hist/hist.sum(axis=1,keepdims=True))@inverse.T
        _,block=projected(h,last["bases"][s:],freq)
        a=diagonalize(h)[2][::h.active+1,::h.active+1]
        match(np.trace(a@block@block)/np.trace(block@block),info["energy"])
        delta=1000*abs(row["fci"]-info["energy"])
        row.update(energy=info["energy"],abs_mha=delta,se=info["se"],
                   joint=bool(delta<=1.6 and row["fidelity"]>=.99))
    keys=["id","r","energy","abs_mha","se","fidelity","joint"]
    dump(folder/"secondary.json",dict(estimate="real projected block squared, same final counts",
         summary=summarize(rows),points=[{k:r[k] for k in keys} for r in rows]))


if __name__=="__main__":
    analyze(Path(sys.argv[1]))
