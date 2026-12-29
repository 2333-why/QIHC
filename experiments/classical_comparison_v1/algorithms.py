"""Classical optimization on a supplied binary program. No answer is an input."""

from time import perf_counter
import numpy as np
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import objective, violations
from qihc.generic.solver_baselines import cp_sat, milp, sampling
from experiments.blind_transfer_v1.common import require
from experiments.blind_transfer_v1.replay import block
from experiments.full_policy_v1.run import heat, after, factors, policy
from experiments.conditional_archive_v1.readout import finish

HEURISTICS = ("sa", "pt", "ga", "tabu", "guided")
EXACT = ("cp_sat", "highs", "scip")
METHODS = (*HEURISTICS, *EXACT)
BUDGET = 2048


def costs(m, x):
    v = violations(m, x).sum(axis=-1)
    f = objective(m, x) * (1 if m["objective"]["sense"] == "min" else -1)
    return v, f


def genetic(m, rng):
    """Elitist binary GA. Score 64 initial strings and 31 generations of 64."""
    n = len(m["variables"])
    x = rng.integers(0, 2, (64, n))
    v, f = costs(m, x)
    order = np.lexsort((rng.random(64), f, v))
    x, v, f = x[order], v[order], f[order]
    used = len(x)
    while used < BUDGET:
        # The sorted population makes the smaller index the tournament winner.
        parents = rng.integers(0, 64, (2, 64, 2)).min(axis=2)
        y = np.where(rng.random((64, n)) < 0.5, x[parents[0]], x[parents[1]])
        y ^= (rng.random((64, n)) < 1 / n).astype(y.dtype)
        vy, fy = costs(m, y)
        used += len(y)
        v, f = np.concatenate((v, vy)), np.concatenate((f, fy))
        keep = np.lexsort((rng.random(len(v)), f, v))[:64]
        x, v, f = np.vstack((x, y))[keep], v[keep], f[keep]
    return x[0].tolist(), used


def tabu(m, rng):
    """Best one-flip neighbor, square-root tenure and global-best aspiration."""
    n = len(m["variables"])
    x = rng.integers(0, 2, n)
    v, f = costs(m, x[None, :])
    best = (v[0], f[0])
    inc = x.copy()
    until = np.zeros(n, int)
    tenure = max(1, int(np.sqrt(n)))
    t, used = 0, 1
    while used < BUDGET:
        sites = rng.permutation(n)[: BUDGET - used]
        y = np.tile(x, (len(sites), 1))
        y[np.arange(len(y)), sites] ^= 1
        v, f = costs(m, y)
        used += len(y)
        asp = (v < best[0]) | ((v == best[0]) & (f < best[1]))
        denied = (until[sites] > t) & ~asp
        # The randomized order of sites breaks equal-cost ties.
        j = int(np.lexsort((np.arange(len(v)), f, v, denied))[0])
        x = y[j]
        if (v[j], f[j]) < best:
            best = (v[j], f[j])
            inc = x.copy()
        until[sites[j]] = t + 1 + tenure
        t += 1
    return inc.tolist(), used


def guided(m, cid, s):
    fac = block(m)
    if fac is not None:
        return finish(m, fac, cid, s, False)
    if (
        len(m["variables"]) < 8
        or m["logic"]
        or any((v["lower"], v["upper"]) != (0, 1) for v in m["variables"])
    ):
        return policy(m, cid, s, False)[0]
    fac = factors(m)
    x = heat(m, fac, cid, s, False, True)
    return after(m, fac, cid, s, x, False)["program"]


def run(m, cid, s, method):
    require(method in METHODS, "algorithm")
    if not m:
        return dict(x=None, status="no_parse", seconds=None, proof=False, count=0)
    t = perf_counter()
    if method in EXACT:
        z = (
            cp_sat.solve(m, 5.0, seed=s, include_build=True)
            if method == "cp_sat"
            else milp.solve(m, method, 5.0, seed=s)
        )
        return dict(
            x=z["x"],
            status=z["status"],
            proof=bool(z.get("optimality_proven")),
            seconds=perf_counter() - t,
            count=None,
        )
    k = seed(cid, s, "search")
    if method in ("sa", "pt"):
        z = sampling.solve(
            m, method, seconds=60.0, seed=k, chains=16, max_evaluations=BUDGET
        )
        x, count = z["x"], z["candidate_evaluations"]
    elif method in ("ga", "tabu"):
        x, count = (genetic if method == "ga" else tabu)(m, np.random.default_rng(k))
    else:
        x, count = guided(m, cid, s), BUDGET
    require(count == BUDGET, "incomplete budget")
    return dict(
        x=x, status="budget", proof=False, seconds=perf_counter() - t, count=count
    )
