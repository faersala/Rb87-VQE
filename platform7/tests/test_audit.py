import ast
from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest

from platform7.chemistry import build
from platform7.verification.audit import ledger,inspect
from platform7.verification.io import read
from platform7.verification.metrics import summarize
from platform7.verification.reference import validate_fci
from platform7.verification.run import BASE,generate,checksum


def test_solver_isolation():
    for folder in ("chemistry","vqe","hardware","physics"):
        for path in (BASE/folder).glob("*.py"):
            tree=ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node,(ast.Import,ast.ImportFrom)):
                    for name in [getattr(node,'module','') or '']+[n.name for n in node.names]:
                        assert not set(name.split('.')) & {'verification','fci','mcscf'}


@pytest.mark.parametrize("name,r,e",[("H2",.74,-1.13728383449),("LiH",1.6,-7.88107204403)])
def test_fci(name,r,e):
    assert abs(validate_fci(build(name,r))-e)<1e-9


@pytest.mark.parametrize("name",["H2","LiH"])
def test_locked(name):
    folder=BASE/"experiments"/name
    lock=read(folder/"lock.json")
    assert lock["source"]==checksum()
    grid=generate(name,lock["entropy"])
    assert lock["grid"]==grid and len({g["seed"] for g in grid})==32
    assert min(np.diff([p["r"] for p in grid]))>0
    rows=read(folder/"points.json")
    original=summarize(rows)
    assert all(read(folder/"summary.json")[k]==v for k,v in original.items())
    rows[0].update(energy=None,abs_mha=None,fidelity=0,joint=False)
    score=summarize(rows)
    assert not score["passed"] and score["mae"]["n"]==31 and score["joint"]["n"]==32
    raw=read(folder/"raw/00.json.gz")
    assert inspect(raw)["replay_mha"]<1e-8
    fake=deepcopy(raw)
    fake["result"]["history"][-1]["counts"][0][0]+=1
    with pytest.raises(ArithmeticError):
        ledger(fake["result"],fake["hardware"],fake["config"])
    fake=deepcopy(raw)
    fake["result"]["history"][-1]["energy"]+=.002
    with pytest.raises(ArithmeticError):
        inspect(fake)
