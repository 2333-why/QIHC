"""Matched probes for training and for editing, never consult any test labels."""

import numpy as np
from qihc.generic.solver_baselines.sampling import solve
from qihc.generic.bounded import objective, violations
from qihc.experiment_runtime.pbit_control import seed
from experiments.pvcd_cycle_v1.evidence import compatible, cards_from_states
from .common import SOURCES


def starts(m, cid, source):
    if source not in SOURCES:
        raise ValueError(source)
    lo = np.array([v["lower"] for v in m["variables"]])
    hi = np.array([v["upper"] for v in m["variables"]])
    for i in range(12):
        s = seed(cid, "paper_probe", i)
        if source == "uniform":
            xs = np.random.default_rng(s).integers(lo, hi + 1, (128, len(lo)))
            v = violations(m, xs).sum(axis=1)
            f = objective(m, xs) * (1 if m["objective"]["sense"] == "min" else -1)
            yield xs[np.lexsort((f, v))[0]].tolist()
        else:
            yield solve(m, source, 3600, seed=s, chains=4, max_evaluations=128)["x"]


def pairs(m, cid, source):
    rng = np.random.default_rng(seed(cid, "neighbors"))
    bounds = m["variables"]
    free = [i for i, v in enumerate(bounds) if v["lower"] != v["upper"]]
    found = []
    for x in starts(m, cid, source):
        xs = [x]
        for i in rng.permutation(free)[:12]:
            for d in (-1, 1):
                y = x.copy()
                y[i] += d
                if bounds[i]["lower"] <= y[i] <= bounds[i]["upper"]:
                    xs.append(y)
        r = violations(m, np.asarray(xs))
        f = objective(m, np.asarray(xs))
        cuts = np.count_nonzero((r > 0) != (r[0] > 0), axis=1)
        j = max(range(1, len(xs)), key=lambda i: (cuts[i], abs(f[i] - f[0])), default=0)
        found.append((cuts[j], x, xs[j]))
    found.sort(key=lambda t: -t[0])
    return [(x, y) for _, x, y in found[:6]]


def labels(row):
    m, g = row["candidate"], row["gold"]
    if not compatible(m, g):
        return {a: [] for a in SOURCES}
    return {
        a: cards_from_states(m, g, list(starts(m, row["case"]["id"], a)), limit=6)
        for a in SOURCES
    }
