"""Frozen geometry-level acceptance. No solver imports."""
import numpy as np
from math import sqrt


def describe(values, rng):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return None
    boot = rng.integers(0,len(a),size=(10000,len(a)))
    return dict(n=len(a),mean=float(a.mean()),ci95=np.quantile(a[boot].mean(axis=1),[.025,.975]).tolist(),
                **dict(zip(("min","p05","p25","median","p75","p95","max"),
                           np.quantile(a,[0,.05,.25,.50,.75,.95,1]).tolist())))


def proportion(count,n):
    p = count/n
    z = 1.959963984540054
    half = z*sqrt(p*(1-p)/n+z*z/(4*n*n))
    return dict(n=n,count=count,rate=p,ci95=[max(0.,(p+z*z/(2*n)-half)/(1+z*z/n)),
                                             min(1.,(p+z*z/(2*n)+half)/(1+z*z/n))])


def summarize(rows):
    n = len(rows)
    valid = [r for r in rows if r["energy"] is not None]
    mae = describe([r["abs_mha"] for r in valid], np.random.default_rng(71037))
    f = describe([r["fidelity"] for r in rows], np.random.default_rng(71037))
    count = lambda key: sum(r[key] for r in rows)
    total = {k:count(k) for k in ("shots","loads","ready","declared","single","cz",
                                   "seconds","controller_s","cloud_s","setup_s","depth","timeouts","echo","moves","pulses","good","failed_calls")}
    rate = total["ready"]/total["loads"] if total["loads"] else 0
    improvement = [1000*abs(r["hf"]-r["fci"])-r["abs_mha"] for r in valid]
    return dict(points=n, valid=len(valid),mae=mae, fidelity=f, total=total,
                readiness=rate, launch_precision=total["ready"]/max(1,total["declared"]),
                energy_pass=proportion(sum(r["abs_mha"]<=1.6 for r in valid),n),
                state_pass=proportion(sum(r["fidelity"]>=.99 for r in rows),n),
                joint=proportion(sum(r["joint"] for r in rows),n),
                min_entangled=min(r["entangled"] for r in rows),
                max_entangled=max(r["entangled"] for r in rows),
                mean_ceiling=np.mean([r["ceiling"] for r in rows]),
                mean_conditional=np.mean([r["conditional"] for r in rows]),
                mean_hf_improvement_mha=np.mean(improvement) if valid else None,
                worst_energy_id=max(valid,key=lambda r:r["abs_mha"])["id"] if valid else None,
                worst_state_id=min(rows,key=lambda r:r["fidelity"])["id"],
                sample_min=min(valid,key=lambda r:r["energy"])["r"] if valid else None,
                passed=bool(n==len(valid)==32 and mae["mean"]<=1.6 and f["mean"]>=.99
                            and rate>=.30 and (rows[0]["name"]=="H2" or max(
                                r["entangled"] for r in rows)>=6)))
