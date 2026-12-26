"""Acquisition boundary. The controller sees histograms and declarations only."""
import numpy as np

from .. import physics

LIMIT = 16


def loading(rng, requested, declared, ready):
    """Run-length bins 1..16 until declaration, then an explicit timeout bin."""
    if not 0 <= ready <= declared <= 1:
        raise ValueError("invalid declaration channels")
    bins = np.r_[declared*(1-declared)**np.arange(LIMIT),(1-declared)**LIMIT]
    histogram = np.array([rng.multinomial(int(count),bins) for count in requested])
    launches = requested - histogram[:,-1]
    loads = histogram @ np.r_[np.arange(1,LIMIT+1),LIMIT]
    return histogram, launches, loads


def sample(gates, hw, bases, requested, rng, ideal=False, exact=False):
    if exact and not ideal:
        raise ValueError("analytic mode only for noiseless diagnostic")
    rho,survive,prep = physics.prepare(gates,hw,ideal=ideal)
    yes,lost,no,costs = physics.probabilities(rho,survive,bases,hw,ideal=ideal,conditional=True)
    if len(yes)!=len(bases) or len(costs)!=len(bases):
        raise ValueError("malformed basis metadata")
    for probability in (yes,lost,no):
        if probability.min() < -1e-10 or not np.allclose(probability.sum(axis=1),1,atol=1e-8,rtol=0):
            raise ArithmeticError("invalid measurement probabilities")
    if exact:
        return yes, dict(shots=0,declared=0,ready=0,loads=0,seconds=0.,single=0,
                         cz=0,depth=0,prep=prep,analytic=True)
    d,r = (1.,1.) if ideal else (hw["declared"], hw["ready"])
    hist, launches, loads = loading(rng,requested,d,r)
    true = rng.binomial(launches,r/d) if d else np.zeros_like(launches)

    def draw(numbers,probability):
        q = np.maximum(probability,0)
        q /= q.sum(axis=1,keepdims=True)
        return np.array([rng.multinomial(int(n),p) for n,p in zip(numbers,q)])

    # Marginalize hidden events into the observed histogram BEFORE estimation.
    good = rng.binomial(true,survive)
    counts = draw(good,yes) + draw(true-good,lost) + draw(launches-true,no)
    metrics = dict(shots=int(requested.sum()),loads=int(loads.sum()),
                   declared=int(launches.sum()),ready=int(true.sum()),
                   timeouts=int(hist[:,-1].sum()),load_bins=hist.tolist(),
                   ready_by_group=true.tolist(),good_by_group=good.tolist(),good=int(good.sum()),prep=prep,basis_costs=costs)
    for key in ("seconds","single","cz","depth","moves","pulses","echo"):
        value = prep.get(key,0)*metrics["declared"] + sum(
            n*g.get(key,0) for n,g in zip(launches,costs))
        if key=="seconds":
            metrics[key] = float(value + metrics["loads"]*hw["load_s"])
        else:
            metrics[key] = int(value)
    return counts,metrics
