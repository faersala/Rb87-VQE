"""Manager's finite experiment harness. All offline comparisons follow solve()."""
from time import perf_counter
from pathlib import Path
from hashlib import sha256
from functools import lru_cache
import numpy as np

from .io import dump,read
from .reference import analyze
from .. import chemistry, physics

BASE = Path(__file__).resolve().parents[1]
DEV = {"H2":[.45,.74,1.4,2.6],"LiH":[1.10,1.60,2.40,3.30,4.2]}


def checksum():
    inputs = [BASE/"requirements.txt", BASE/"hardware/motion.json",
              BASE/"management/ACCEPTANCE.md"]
    inputs.extend(BASE/"hardware"/s for s in ("__init__.py","motion.py"))
    for part in ("chemistry","vqe","physics"):
        inputs += list((BASE/part).glob("*.py"))
    inputs.extend(BASE/"verification"/s for s in ("reference.py","study.py","metrics.py","run.py","io.py","audit.py"))
    out = sha256()
    for path in sorted(inputs):
        out.update(str(path.relative_to(BASE)).encode())
        out.update(path.read_bytes())
    return out.hexdigest()


def configuration(profile, **kw):
    k = dict(train=600000,final=1000000,sweeps=3,ansatz="pair",mode="detect",
             optimizer="rotosolve",orbitals=True,allocation="weighted",grouped=True,
             ideal=False,exact=False)
    chem = dict(orbitals=kw.pop("basis_rotation","canonical"),mapping=kw.pop("mapping","jw"),
                active=kw.pop("active",None))
    hw = dict(profile=profile,**kw.pop("hw",{}))
    return dict(chem=chem,hw=hw,method=k | kw)


def create(name,r,config):
    H = chemistry.build(name,r,**config["chem"])
    n = 2 if config["method"]["ansatz"]=="pair2" else H.nqubits
    return H,physics.build(n,**config["hw"])


def run_case(path,name,r,config,seed,tag,idx=0,*,budget=None):
    from ..vqe import solve
    method = config["method"]
    start = perf_counter()
    H,hw = create(name,r,config)
    started = perf_counter()
    result = solve(H,hw,seed,**method)
    elapsed = perf_counter()-started
    raw = dict(name=name,r=r,seed=int(seed),config=config,tag=tag,id=idx,hardware=hw,
               result=result,cloud_s=elapsed,setup_s=started-start,budget=budget)
    dump(path,raw)
    return raw


def assess(raw, audit=True):
    t = raw["result"]
    cfg = raw["config"]
    H = chemistry.build(raw["name"],raw["r"],**cfg["chem"])
    hw = raw["hardware"]
    details = analyze(H,hw,t,ideal=cfg["method"]["ideal"],audit=audit)
    cost = {k:t.get(k,0) for k in ("energy","seconds","controller_s","single","updates","good","groups","iterations","failed_calls","cz","depth",
            "loads","declared","ready","shots","timeouts","se","projection","discarded",
            "raw_energy","readout_energy","echo","moves","pulses")}
    row = {k:raw[k] for k in ("name","r","tag","seed","id","cloud_s","setup_s","budget")}
    return row | cost | details | dict(profile=hw["profile"],atoms=hw["atoms"],
            width=hw["nqubits"],measured_terms=t["terms"],strategy=cfg["method"]["ansatz"],mapping=H.mapping,
            model_ready=hw["ready"], evaluations=len(t["history"]),
            trace=[call.get("energy") for call in t["history"]],
            prep_single=details["gate_meta"]["single"],prep_cz=details["gate_meta"]["cz"],
            prep_depth=details["gate_meta"]["depth"])


def evaluate(path, *args, **kwargs):
    raw = run_case(path,*args,**kwargs)
    return assess(raw,audit=False)


def rank(rows):
    if any(r["energy"] is None or r["model_ready"]<.30 for r in rows):
        return (float("inf"),float("inf"))
    return (max(np.mean([r["abs_mha"] for r in rows])/1.6,
                (1-np.mean([r["fidelity"] for r in rows]))/.01),
            sum(r["seconds"] for r in rows))


def proposals(name):
    for profile in ("nominal","quiet","fast","compact"):
        for ansatz in (("pair2","pair") if name=="H2" else ("pair",)):
            yield configuration(profile,ansatz=ansatz,orbitals=name=="LiH")
        if name=="LiH":
            yield configuration(profile,basis_rotation="mp2")
    if name=="LiH":
        for profile in ("fast","compact"):
            yield configuration(profile,orbitals=False,basis_rotation="mp2")
            yield configuration(profile,sweeps=6,train=1000000,basis_rotation="mp2")
    else:
        yield configuration("fast",ansatz="pair2",orbitals=False,mode="readout")
        yield configuration("fast",ansatz="pair2",orbitals=False,mode="bare")


def screen(name,folder,options=None):
    folder=Path(folder)
    if folder.exists():
        raise FileExistsError(folder)
    rows, report = [], []
    for j,cfg in enumerate(proposals(name) if options is None else options):
        tag = f"d{j:02d}"
        current=[]
        for i,r in enumerate(DEV[name]):
            raw = folder/f"{tag}-{i}.json.gz"
            current.append(evaluate(raw,name,r,cfg,71031+i,tag,i))
        score,sec = rank(current)
        entry = dict(tag=tag,config=cfg,score=score if np.isfinite(score) else None,
                     time_s=sec if np.isfinite(sec) else None,
                     mae=np.mean([v["abs_mha"] for v in current]) if np.isfinite(score) else None,
                     f=np.mean([v["fidelity"] for v in current]),ready=current[0]["model_ready"])
        report.append(entry)
        print(name,tag,entry["mae"],entry["f"],score,flush=True)
        rows.extend(current)
        dump(folder/"development.json",rows)
        dump(folder/"ranking.json",report)
    winner=min((d for d in report if d["score"] is not None),
               key=lambda d:(d["score"],d["time_s"]))
    dump(folder/"winner.json",winner)
    validation=[evaluate(folder/f"validation-{i}.json.gz",name,r,winner["config"],
                         int(np.random.SeedSequence([71032,i]).generate_state(1)[0]),"validation",i) for i,r in enumerate(DEV[name])]
    dump(folder/"validation.json",validation)


if __name__=="__main__":
    from sys import argv
    screen(argv[1],argv[2])
