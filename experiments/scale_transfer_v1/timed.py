"""Limit comparisons to external monotone clock snapshots, including incumbents."""

import io
import json, os, sys, subprocess
import numpy as np

from experiments.scale_cut_v1.engines import check, need, run as original

ARMS = ("heat", "metro", "sa", "tabu", "burer", "cp", "scip", "highs")
MLP = ("cp", "scip", "highs")
SPECIAL = ("sa", "tabu", "burer")
BUDGETS = (25, 100, 500, 2000)
SEEDS = (17, 29, 43)


def via_highs(e, warm, seed, budgets, warm_ms):
    if os.name == "nt":
        import psutil

        core = psutil.Process().cpu_affinity()
    else:
        core = list(os.sched_getaffinity(0))
    need(len(core) == 1, "HiGHS affinity")
    f = io.BytesIO()
    np.savez(
        f, e=e, warm=warm, seed=seed, budgets=budgets, warm_ms=warm_ms, core=core[0]
    )
    data = subprocess.check_output(
        [sys.executable, "-m", "experiments.scale_transfer_v1.highs"],
        input=f.getvalue(),
        timeout=max(120, 60 + 4 * budgets[-1] / 1000.0),
    )
    return json.loads(data)


def run(method, e, warm, seed, budgets, warm_ms):
    if method in ("cp", "scip"):
        # SCIP on Windows can stop almost a second before its internal limit.
        padded = tuple(budgets) + (budgets[-1] + (1350 if method == "scip" else 100),)
        r = original(method, e, warm, seed, padded, warm_ms)
        for key in ("search", "total"):
            r[key].pop()
        r["certified"] = r["certified"] and r["solve_ms"] <= budgets[-1]
        if not r["certified"]:
            r["ub"] = None
        r["limit_ms"] = padded[-1]
    elif method == "highs":
        r = via_highs(e, warm, seed, budgets, warm_ms)
        r["limit_ms"] = budgets[-1] + 100
    else:
        r = original(method, e, warm, seed, budgets, warm_ms)
    need(
        r["certified"] or r["solve_ms"] >= budgets[-1],
        f"{method} early stop at {r['solve_ms']} ms",
    )
    return check(r, e, warm, budgets, warm_ms)
