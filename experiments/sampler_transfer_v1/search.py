"""Two equal-budget endings of exactly the same stochastic search prefix."""

import time

import numpy as np

from qihc.generic.bounded import objective, violations
from qihc.generic.solver_baselines.sampling import solve
from qihc.experiment_runtime.pbit_control import seed

METHODS = ("pbit", "sa", "pt")
BUDGET, RESERVE, CHAINS = 2048, 256, 16


def polish(model, start, rng):
    """Rank legal one- and two-coordinate moves using only the predicted model."""
    x = np.array(start, dtype=int)
    bounds = model["variables"]
    lo = np.array([v["lower"] for v in bounds])
    hi = np.array([v["upper"] for v in bounds])
    movable = np.flatnonzero(lo != hi)
    sign = 1 if model["objective"]["sense"] == "min" else -1
    used = 0
    # Re-evaluate the incumbent in each batch and charge it to the reserve.
    while used < RESERVE and len(movable):
        count = min(32, RESERVE - used)
        neighbors = np.tile(x, (count, 1))
        for k in range(1, count):
            n = 2 if k % 2 == 0 and len(movable) >= 2 else 1
            selected = rng.choice(movable, size=n, replace=False)
            direction = rng.choice([-1, 1], size=n)
            direction[x[selected] == lo[selected]] = 1
            direction[x[selected] == hi[selected]] = -1
            neighbors[k, selected] += direction
        residual = violations(model, neighbors).sum(axis=1)
        costs = sign * objective(model, neighbors)
        idx = np.lexsort((np.arange(count), costs, residual))[0]
        x = neighbors[idx]
        used += count
    return x.tolist(), used


def endpoints(model, method, case_id, replicate):
    # The archive contains the best point at initialization and every improvement.
    # Its prefix is independent of future draws. Both policies share the full-run
    # cooling schedule until the branch point.
    full = solve(
        model,
        method,
        seconds=3600,
        seed=seed(case_id, replicate, "search"),
        chains=CHAINS,
        max_evaluations=BUDGET,
        collect_trace=True,
    )
    fixed = all(v["lower"] == v["upper"] for v in model["variables"])
    expected = CHAINS if fixed else BUDGET
    if full["candidate_evaluations"] != expected:
        raise RuntimeError("Sampler did not exhaust the registered evaluation budget")
    prefix = CHAINS if fixed else BUDGET - RESERVE
    start = next(r["x"] for r in reversed(full["trace"]) if r["evaluations"] <= prefix)
    tick = time.monotonic()
    x, extra = polish(
        model, start, np.random.default_rng(seed(case_id, replicate, "polish"))
    )
    if prefix + extra != expected:
        raise RuntimeError("Search arms have different evaluation budgets")
    return dict(
        raw=full["x"],
        repaired=x,
        prefix=start,
        evaluations=expected,
        prefix_evaluations=prefix,
        accepted_swaps=full["accepted_swaps"],
        full_seconds=full["seconds"],
        polish_seconds=time.monotonic() - tick,
    )
