"""Finite-shot VQE and an explicit ideal-only diagnostic, no ground-state inputs."""
from math import pi

import numpy as np

from ..chemistry import rotate
from .acquire import sample
from .circuit import initial, compile_gates
from .measure import (allocate, full_estimate, full_plan, full_terms, full_weights,
                      projected_estimate, projected_plan, pair_weights)
from .update import rotosolve, orbital_step


def _evaluate(H, hw, seed, gates, budget, *, compact, mode, grouped, allocation,
              remeasure, ideal, exact):
    fp,fn = (0.,0.) if ideal else (hw["false_positive"],hw["false_negative"])
    detect = mode in ("detect","distill")
    full = not detect or remeasure
    hplan = full_plan(H,compact,grouped) if full else None
    pplan = projected_plan(H.active,compact,fp,fn) if detect else None
    settings = hplan[1] if full else []
    bases = [basis for basis,_ in settings]
    split = len(bases)
    if detect:
        bases.extend(pplan[0])
    row = dict(groups=len(bases), full_groups=split, bases=bases, energy=None, se=None,
               raw_energy=None,readout_energy=None,projection=None,discarded=None)
    if budget < len(bases) and not exact:
        row["failure"] = "budget_below_groups"
        return row
    total = len(bases) if exact else budget
    if detect:
        n_full = max(split,min(total-len(pplan[0]),total//5)) if full else 0
    else:
        n_full = total
    requests = []
    if full:
        requests.extend(allocate(n_full,full_weights(settings),allocation))
    if detect:
        requests.extend(allocate(total-n_full,pair_weights(H,compact),allocation))
    requests = np.array(requests,dtype=int)
    counts,cost = sample(gates,hw,bases,requests,seed,ideal,exact)
    row.update(cost)
    row.update(counts=counts.tolist(), requested=[] if exact else requests.tolist())
    if full:
        raw,raw_se = full_estimate(hplan,counts[:split],0.,0.)
        corrected,corrected_se = full_estimate(hplan,counts[:split],fp,fn)
        row.update(raw_energy=raw,readout_energy=corrected,raw_se=raw_se,readout_se=corrected_se)
        if not detect:
            row.update(energy=raw if mode=="bare" else corrected,
                       se=raw_se if mode=="bare" else corrected_se)
    if detect:
        row.update(projected_estimate(pplan,counts[split:],H,distill=mode=="distill"))
    if np.min(counts.sum(axis=1)) <= 0 or row["energy"] is None:
        row.update(energy=None,se=None,failure="empty_group_or_projection")
    if exact:
        row.update(se=None,raw_se=None,readout_se=None,discarded=None)
    return row


def solve(H, hw, seed, *, ansatz="pair", mode="detect", optimizer="rotosolve",
          ideal=False, exact=False, train=600000, final=1000000, sweeps=3,
          orbitals=True, allocation="weighted", grouped=True):
    """A finite request. The independently sampled final estimate never selects angles."""
    if exact and not ideal:
        raise ValueError("analytic mode requires ideal=True")
    if mode not in ("bare","readout","detect","distill") or optimizer not in ("rotosolve","spsa"):
        raise ValueError("mode/optimizer not supported")
    if mode in ("detect","distill") and (ansatz not in ("pair","pair2","hf") or H.mapping!="jw"):
        raise ValueError("pair detection assumes paired JW states")
    compact = ansatz=="pair2"
    if hw["nqubits"] != (2 if compact else H.nqubits):
        raise ValueError("hardware width differs from ansatz")
    if not (1<=sweeps<=30 and 0<=train<=1000000 and 0<final<=1000000):
        raise ValueError("invalid budget")
    rotation = np.eye(H.active)
    current = H
    theta = initial(H,ansatz)
    orbitals = bool(orbitals and mode in ("detect","distill") and H.active>2 and ansatz=="pair")
    count = len(theta)
    training = count and (train or exact)
    niter = sweeps if optimizer=="rotosolve" else sweeps*max(1,count)*2
    per = 5*count if optimizer=="rotosolve" else 2
    nevals = niter*(per + 1) if training else 0
    ss = np.random.SeedSequence(seed)
    schedule,training_seed,holdout_seed = ss.spawn(3)
    train_rng = np.random.default_rng(training_seed)
    final_rng = np.random.default_rng(holdout_seed)
    sign_rng = np.random.default_rng(schedule)
    history = []

    def evaluate(t, stage, iteration, remeasure=False):
        gates = compile_gates(H.nqubits,t.tolist(),ansatz,H.mapping)
        shots = final if remeasure else train//nevals + int(len(history)<train%nevals)
        row = _evaluate(current,hw,final_rng if remeasure else train_rng,gates,shots,
                        compact=compact,mode=mode,grouped=grouped,allocation=allocation,
                        remeasure=remeasure,ideal=ideal,exact=exact)
        row.update(stage=stage,iteration=iteration,theta=t.tolist(),rotation=rotation.tolist())
        history.append(row)
        # Only these two experimentally estimable quantities reach update routines.
        return row["energy"],row.get("moments")

    updates = 0
    if training:
        for step in range(niter):
            if optimizer=="rotosolve":
                for j in range(count):
                    values = []
                    for k in range(5):
                        trial = theta.copy()
                        trial[j] += 2*pi*k/5
                        value,_ = evaluate(trial,"angle",step)
                        values.append(value)
                    if None not in values:
                        theta[j] = rotosolve(np.array(values),theta[j])
                        updates += 1
            else:
                direction = sign_rng.choice([-1.,1.],count)
                c = .15/(1+step)**.101
                hi,_ = evaluate(theta+c*direction,"plus",step)
                lo,_ = evaluate(theta-c*direction,"minus",step)
                if hi is not None and lo is not None:
                    gradient = direction*(hi-lo)/(2*c)
                    theta -= np.clip(.6*gradient/(step+2)**.602,-.3,.3)
                    updates += 1
            _,moments = evaluate(theta,"sweep",step)
            if orbitals and moments is not None:
                rotation = orbital_step(H,moments,rotation)
                current = rotate(H,rotation)

    evaluate(theta,"remeasure",niter if training else 0,True)
    last = history[-1]
    result = {k:last.get(k) for k in ("energy","raw_energy","readout_energy","se","projection",
                                      "discarded","groups","full_groups","prep","raw_se","readout_se")}
    result.update(history=history,theta=theta.tolist(),rotation=rotation.tolist(),
                  gates=compile_gates(H.nqubits,theta.tolist(),ansatz,H.mapping),
                  updates=updates,iterations=niter if training else 0,
                  analytic=exact,ideal=ideal,orbital_optimization=orbitals,
                  nqubits=hw["nqubits"],terms=len(full_terms(current,compact)),
                  failed_calls=sum(r["energy"] is None for r in history))
    for key in ("loads","declared","shots","ready","seconds","single","cz",
                "moves","pulses","echo","timeouts","depth","good"):
        result[key] = sum(row.get(key,0) for row in history)
    if mode=="distill":
        result.update(undistilled_energy=last.get("undistilled_energy"),
                      undistilled_se=last.get("undistilled_se"))
    # Preallocated controller slot per cost evaluation, including an orbital fit.
    result["controller_s"] = 0. if exact else .1*len(history)
    result["seconds"] += result["controller_s"]
    result["status"] = "ok" if last["energy"] is not None else last["failure"]
    if training and not updates:
        result.update(status="training_failed",energy=None)
    return result
