"""Separate short-run development control, never entered in locked scores."""
import sys
from pathlib import Path
from .io import read,dump
from .study import evaluate
from .controls import alter


def main(folder):
    config=read(folder/'LiH/lock.json')["selection"]["config"]
    rows=[]
    # The generic 40/60 budget leaves fewer than 25 shots per training evaluation
    # at 600 s. Enforce coverage of every setting before allocating to the final.
    for budget,train,final in [(600,275,150),(3600,1200,1400),(86400,30000,33000)]:
        for i in range(5):
            for mode in ('detect','distill'):
                cfg=alter(config,mode=mode,train=train,final=final,sweeps=1)
                j=len(rows)
                row=evaluate(folder/f"short/{j:02d}.json.gz","LiH",1.60,cfg,7103300+budget+i,
                             mode,j,budget=budget)
                if row["seconds"]>budget:
                    raise ArithmeticError("overrun")
                rows.append(row)
    dump(folder/'short/index.json',rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
