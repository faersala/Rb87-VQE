"""Independent accounting and explicit matrix-element reconstruction, offline only."""
from itertools import combinations
import numpy as np
from .. import chemistry, physics
from .reference import diagonalize, determinant_indices
from .io import read


def check(ok, what):
    if not ok:
        raise ArithmeticError(what)


def match(a,b):
    check(np.allclose(a,b,rtol=1e-11,atol=1e-10),f"{a} != {b}")


def ledger(t,hw,cfg):
    m = cfg['method']
    check(not (m['ideal'] or m['exact'] or t['ideal'] or t['analytic']),"diagnostic on test")
    check(set(cfg["hw"])=={"profile"} and hw["ablate"]=="","diagnostic channel")
    history=t["history"]
    check([i for i,r in enumerate(history) if r["stage"]=="remeasure"]==[len(history)-1],
          "expected one independent final measurement")
    check(history[-1]['theta']==t['theta'] and history[-1]['rotation']==t['rotation'],
          "parameters changed after measurement")
    keys = ("seconds","depth","single","moves","echo","pulses","cz")
    for row in history:
        if 'counts' not in row:
            check(row["energy"] is None,"unmeasured energy")
            continue
        k = row["groups"]
        req,h,c,r,g = (np.asarray(row[a]) for a in ("requested","load_bins","counts",
                                                    "ready_by_group","good_by_group"))
        check(c.shape==(k,2**hw["nqubits"]) and h.shape==(k,17) and
              len(row["bases"])==len(row["basis_costs"])==k,"dimensions")
        check(all(a.dtype.kind in 'iu' and a.min()>=0 for a in [h,c,r,g,req]),"noninteger record")
        fired = req-h[:,-1]
        match(c.sum(axis=1),fired)
        match(h.sum(axis=1),req)
        check(np.all(g<=r) and np.all(r<=fired),"privileged retry")
        match([row[v] for v in ("shots","ready","good","declared","timeouts","loads")],
              [sum(req),sum(r),sum(g),sum(fired),sum(h[:,-1]),sum(h @ np.r_[1:17,16])])
        for key in keys:
            value = sum(fired)*row["prep"][key]+sum(
                cnt*b[key] for cnt,b in zip(fired,row["basis_costs"]))
            if key=="seconds":
                value += hw["load_s"]*row["loads"]
            match(value,row[key])
    for key in keys+("shots","ready","good","declared","timeouts","loads"):
        match(t[key],sum(r.get(key,0) for r in history)+(t["controller_s"] if key=="seconds" else 0))
    check(t['shots']<=m['train']+m['final']<=2000000 and
          history[-1].get("shots",0)<=m["final"]<=1000000,"budget")


def projected(H,bases,freq):
    # Reconstruct <a|rho|b> by expanding |b><a| in tensor-product Paulis.
    # All spectators are in |0>. Only even Y parity contributes to Re.
    m,n = H.active,len(bases[0])
    a = determinant_indices(m,"jw",n==2)[::m+1]
    matrix = np.diag(freq[0,a])
    x = np.arange(2**n)
    check(bases[0]=="Z"*n,"diagonal basis")
    used = {0}
    for i,j in combinations(range(m),2):
        mask = a[i]^a[j]
        flip = [k for k in range(n) if mask>>k&1]
        z = np.array([(-1)**int(v).bit_count() if not v & ~int(mask) else 0 for v in x])
        rows = [g for g,b in enumerate(bases) if [k for k,s in enumerate(b) if s!="Z"]==flip]
        check(len(rows)==len({bases[g] for g in rows})==2**(len(flip)-1),"exchange settings")
        for g in rows:
            used.add(g)
            phase = np.prod([1j*(-1)**int((a[i]>>k)&1) for k in flip if bases[g][k]=='Y'])
            check(phase.imag==0,"odd imaginary contribution")
            matrix[i,j] += phase.real*(freq[g] @ z)/2**len(flip)
        matrix[j,i] = matrix[i,j]
    check(len(used)==len(bases),"unused setting")
    paired = diagonalize(H)[2][::m+1,::m+1]
    return np.trace(matrix@paired)/np.trace(matrix),matrix/np.trace(matrix)


def inspect(raw):
    t,hw,cfg = (raw[k] for k in ('result','hardware','config'))
    ledger(t,hw,cfg)
    if t["energy"] is None:
        return {}
    check(cfg["method"]["mode"]=="detect","frozen audit expects paired detection")
    H = chemistry.build(raw["name"],raw["r"],**cfg["chem"])
    H = chemistry.rotate(H,t["rotation"])
    n = hw["nqubits"]
    fp,fn = hw["false_positive"],hw["false_negative"]
    response = np.array([[1-fp,fn],[fp,1-fn]])
    kernel = np.linalg.inv(response)
    inv = np.array([[1.]])
    for _ in range(n):
        inv = np.kron(inv,kernel)
    last = t["history"][-1]
    # Verify every angle, optimizer and final measurement against observed counts.
    for row in t["history"]:
        if row["energy"] is None:
            continue
        s = row["full_groups"]
        hist = np.array(row["counts"][s:])
        freq = (hist/hist.sum(axis=1,keepdims=True)) @ inv.T
        hr = H if row is last else chemistry._rotated(
            chemistry.integrals(raw['name'],raw['r'],orbitals=cfg["chem"]["orbitals"]),row["rotation"])
        energy,matrix = projected(hr,row["bases"][s:],freq)
        match(energy,row["energy"])
        match(np.r_[matrix.diagonal(),2*matrix[np.triu_indices(H.active,1)]],row["moments"])
    match(energy,t["energy"])
    rho,alive,meta = physics.prepare(t["gates"],hw)
    check(meta==t["prep"],"preparation")
    prob,_ = physics.probabilities(rho,alive,last["bases"][s:],hw)
    prediction,_ = projected(H,last["bases"][s:],prob@inv.T)
    return dict(infinite_at_theta=prediction, sampling_mha=1000*(energy-prediction),
                replay_mha=1000*abs(energy-t["energy"]), z_attempts=sum(last["counts"][s]),
                final_groups=last["groups"], final_full_groups=s,
                final_shots=last['shots'],training_shots=t["shots"]-last['shots'])


def offline(folder):
    from pathlib import Path
    folder=Path(folder)
    rows=read(folder/'points.json')
    for row in rows:
        raw=read(folder/f"raw/{row['id']:02d}.json.gz")
        for k,v in inspect(raw).items():
            match(v,row[k])
    print(folder,len(rows),'ledgers and projected measurements verified')


if __name__=='__main__':
    import sys
    for folder in sys.argv[1:]:
        offline(folder)
