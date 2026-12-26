"""One locked solve per geometry. Finish and archive the full batch before scoring."""
import argparse
import csv
import secrets
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np

from .audit import check,inspect
from .io import dump,read
from .metrics import summarize
from .study import BASE, assess, checksum, run_case

LIMITS = {"H2":(.30,3.),"LiH":(1.,4.50)}


def generate(name, entropy):
    gen = np.random.SeedSequence(entropy)
    geom,*seeds = gen.spawn(33)
    low,high = LIMITS[name]
    x = low+(high-low)*(np.arange(30)+np.random.default_rng(geom).random(30))/30
    return [dict(id=i,r=float(r),seed=int(s.generate_state(1,dtype=np.uint64)[0]))
            for i,(r,s) in enumerate(zip(np.r_[low,x,high],seeds))]


def first(name, path):
    def git(*cmd):
        return subprocess.check_output(["git",*cmd],cwd=BASE,text=True).strip()
    check(not git("status","--porcelain","--","chemistry","hardware","physics","vqe",
                  "verification","management/ACCEPTANCE.md","requirements.txt",
                  "experiments/search-"+name),"commit frozen inputs first")
    if name=="LiH":
        check(read(BASE/"experiments/H2/summary.json")["points"]==32,"H2 first")
    winner=read(BASE/f"experiments/search-{name}/winner.json")
    lock=dict(name=name,source=checksum(),commit=git("rev-parse","HEAD"),selection=winner)
    entropy=secrets.randbits(128)
    dump(path,lock | dict(entropy=entropy,grid=generate(name,entropy)))


def process(folder):
    manifest=read(folder/"lock.json")
    name=manifest["name"]
    check(manifest["source"]==checksum(),"source mismatch")
    check(manifest["grid"]==generate(name,manifest["entropy"]),"grid altered")
    config=manifest["selection"]["config"]
    for g in manifest['grid']:
        path=folder/f"raw/{g['id']:02d}.json.gz"
        if not path.exists():
            run_case(path,name,g['r'],config,g['seed'],'locked',g['id'])
        record=read(path)
        check(record["name"]==name and record["config"]==config and
              all(record[k]==v for k,v in g.items()),"wrong trajectory")
    print(name,'closed',len(manifest["grid"]),'trajectories',flush=True)
    check(manifest["source"]==checksum(),"source changed")
    start=perf_counter()
    rows=[]
    for g in manifest["grid"]:
        raw=read(folder/f"raw/{g['id']:02d}.json.gz")
        rows.append(assess(raw) | inspect(raw))
    summary=summarize(rows)
    summary["audit_s"]=perf_counter()-start
    dump(folder/"points.json",rows)
    dump(folder/"summary.json",summary)
    with (folder/"points.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,[k for k,v in rows[0].items() if not isinstance(v,(dict,list))],
                              extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(name,summary,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=LIMITS)
    p.add_argument("out",type=Path)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--first",action="store_true")
    mode.add_argument("--resume",action="store_true")
    mode.add_argument("--replay",type=Path)
    a=p.parse_args()
    lock=a.out/"lock.json"
    if not a.resume:
        a.out.mkdir(parents=True,exist_ok=False)
        if a.first:
            first(a.name,lock)
        else:
            dump(lock,read(a.replay))
    check(read(lock)["name"]==a.name,"molecule")
    process(a.out)


if __name__=="__main__":
    main()
