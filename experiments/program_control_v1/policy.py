"""Inference-only. All controls see the same program, including the cost direction."""

import numpy as np
from qihc.generic.bounded import objective, violations
from qihc.experiment_runtime.pbit_control import seed
from experiments.conditional_search_v1.block import factors, independent, conditional
from experiments.contract_feedback_v1.moves import finish, neighbors
from experiments.decision_audit_v1.policies import schedule
from experiments.local_probes_v1 import control
from experiments.sampler_transfer_v1.search import endpoints


def matched(m, fac, start, cid, s, op):
    """Free equally many random bits. Equally split shared corner effects."""
    x = np.asarray(start, int)
    n = len(x)
    cols = np.arange(n)
    coverage = set()
    u, adj, q, b, sign = fac
    for t, j in enumerate(schedule(op), 1):
        order = np.random.default_rng(seed(cid, s, "blocks", t)).permutation(n)
        size = len(independent(adj, order))
        free = np.random.default_rng(seed(cid, s, "blind-mask", t)).permutation(n)[
            :size
        ]
        k = sum(int(a) << i for i, a in enumerate(x))
        draws, _ = neighbors(
            k,
            n,
            j,
            set(coverage),
            np.random.default_rng(seed(cid, s, "probe141", j, t)),
        )
        parents = (np.asarray(draws[:12])[:, None] >> cols) & 1
        lo = parents[2:].copy()
        lo[:, free] = 0
        hi = lo.copy()
        hi[:, free] = 1
        r0, r1 = np.split(violations(m, np.vstack([lo, hi]))[:, 1:], 2)
        shares = u[:, free]
        dv = (r1 - r0) @ (shares / np.maximum(1, shares.sum(1))[:, None])
        dc = sign * (b[free] + (0.5 * (lo + hi)) @ q[:, free])
        y = parents[2:].copy()
        y[:, free] = np.where(
            (dv == 0) & (dc == 0), y[:, free], (dv < 0) | ((dv == 0) & (dc < 0))
        )
        states = np.vstack([parents[:2], y])
        i = np.lexsort(
            (np.arange(12), sign * objective(m, states), violations(m, states).sum(1))
        )[0]
        x = states[i]
        coverage.update((states @ (1 << cols)).tolist())
    return x.tolist()


def uniform(m, cid, s):
    x = np.random.default_rng(seed(cid, s, "uniform159")).integers(
        2, size=(1792, len(m["variables"]))
    )
    sign = 1 if m["objective"]["sense"] == "min" else -1
    i = np.lexsort(
        (np.arange(len(x)), sign * objective(m, x), violations(m, x).sum(1))
    )[0]
    return x[i].tolist()


def after(m, fac, cid, s, x, extra):
    p = control.trial(m, x, cid, s)
    a = p["rule"]
    args = p["start"], cid, s, a
    dense = np.all(fac[1] | np.eye(len(x), dtype=bool))
    if dense or extra:
        mem = finish(m, *args, True)[0]
    block = mem if dense else conditional(m, fac, *args)[0]
    ret = dict(program=block)
    if extra:
        ret.update(memory=mem, random_mask=mem if dense else matched(m, fac, *args))
    return ret


def run_policy(m, cid, s, extra=False):
    names = ["fixed", "program"] + (
        ["memory", "random_mask", "pt_program", "uniform_program", "pt"]
        if extra
        else []
    )
    if not m:
        return dict.fromkeys(names)
    ep = endpoints(m, "pbit", cid, s)
    if (
        m["logic"]
        or not 8 <= len(m["variables"]) <= 32
        or any((v["lower"], v["upper"]) != (0, 1) for v in m["variables"])
    ):
        if extra:
            raise ValueError("unsupported sensitivity input")
        return dict.fromkeys(names, ep["repaired"])
    fac = factors(m)
    out = dict(fixed=ep["repaired"], **after(m, fac, cid, s, ep["prefix"], extra))
    if extra:
        pt = endpoints(m, "pt", cid, s)
        out["pt"] = pt["repaired"]
        out["pt_program"] = after(m, fac, cid, s, pt["prefix"], False)["program"]
        out["uniform_program"] = after(m, fac, cid, s, uniform(m, cid, s), False)[
            "program"
        ]
    return out
