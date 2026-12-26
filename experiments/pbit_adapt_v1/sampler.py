"""Software heat-bath simulation. No task identifier or reference enters a move."""

import numpy as np
from qihc.generic.bounded import objective, violations
from qihc.generic.factor_search import encoding, objective_scale
from qihc.generic.solver_baselines.sampling import solve
from qihc.experiment_runtime.pbit_control import seed
from experiments.sampler_transfer_v1.search import polish

ARMS = ("shared", "sweep", "soft", "cold")
C = 16
PREFIX = 1792
CUT = 512


def key(m, x):
    return (
        float(violations(m, x).sum()),
        float(objective(m, x)) * (1 if m["objective"]["sense"] == "min" else -1),
    )


def simulate(m, cid, s, mode="shared", start=0):
    # Original random numbers for common coordinate and acceptance tests, plus a
    # separate permutation stream. One asynchronous site update per chain per tick.
    sites, lo = encoding(m)
    rng = np.random.default_rng(seed(cid, s, "search"))
    aux = np.random.default_rng(seed(cid, s, "sweep150"))
    swaps = np.random.default_rng(seed(cid, s, "swap152"))
    b = rng.integers(0, 2, (C, len(sites)))
    x = np.tile(lo, (C, 1))
    for k, (i, w) in enumerate(sites):
        x[:, i] += b[:, k] * w
    sign = 1 if m["objective"]["sense"] == "min" else -1
    scale = objective_scale(m)

    def evaluate(a):
        r = violations(m, a)
        return sign * objective(m, a) / scale, (r * r).sum(1), r.sum(1)

    f, p, v = evaluate(x)
    best = None
    row = np.arange(C)
    ids = np.array([i for i, w in sites], dtype=int)
    wt = np.array([w for i, w in sites])
    ladder = np.geomspace(0.02, 1.0, C)
    accepted = 0
    exchanges = 0
    pilot = None
    at = 0
    moves = 0
    perm = None
    for used in range(C, PREFIX + C, C):
        j = int(np.lexsort((row, f, v))[0])
        k = (v[j], f[j])
        if best is None or k < best:
            best = k
            inc = x[j].astype(int).tolist()
            at = used
        if used == CUT or not sites:
            pilot = dict(
                best_violation=float(best[0]),
                signed_cost=round(float(best[1]), 5),
                feasible=int((v == 0).sum()),
                unique=int(np.unique(x, axis=0).shape[0]),
                acceptance=round(accepted / max(1, used - C), 4),
                stale=used - at,
            )
        if used == PREFIX or not sites:
            break
        kind = mode if used >= start else "shared"
        shared = int(rng.integers(len(sites)))
        if kind in ("sweep", "independent"):
            if kind == "independent":
                idx = aux.integers(len(sites), size=C)
            else:
                if moves % len(sites) == 0:
                    perm = aux.random((C, len(sites))).argsort(axis=1)
                idx = perm[:, moves % len(sites)]
            moves += 1
        else:
            idx = np.full(C, shared)
        y = x.copy()
        y[row, ids[idx]] += (1 - 2 * b[row, idx]) * wt[idx]
        nf, np2, nv = evaluate(y)
        t = 0.02 ** (used / 2048)
        lam = 3.0
        if kind in ("soft", "adaptive"):
            lam = 0.05 * 60 ** (used / PREFIX)
            if kind == "adaptive":
                lam = np.clip(lam * (2.0 if (v == 0).sum() < 4 else 0.5), 0.025, 3.0)
        if kind == "cold":
            t *= 0.25
        if kind in ("ladder", "exchange"):
            t = ladder
        delta = nf + lam * np2 - f - lam * p
        take = rng.random(C) < 1 / (1 + np.exp(np.clip(delta / t, -700, 700)))
        accepted += int(take.sum())
        x[take] = y[take]
        b[row[take], idx[take]] = 1 - b[row[take], idx[take]]
        f[take], p[take], v[take] = nf[take], np2[take], nv[take]
        if kind == "exchange" and used % (C * 16) == 0:
            parity = (used // (C * 16)) % 2
            for i in range(parity, C - 1, 2):
                j = i + 1
                ratio = ((f[i] + 3 * p[i]) - (f[j] + 3 * p[j])) * (1 / t[i] - 1 / t[j])
                if np.log(max(1e-300, swaps.random())) < min(0.0, ratio):
                    for a in (x, b, f, p, v):
                        a[[i, j]] = a[[j, i]]
                    exchanges += 1
    end, extra = polish(m, inc, np.random.default_rng(seed(cid, s, "polish")))
    if used + extra != (2048 if sites else C):
        raise RuntimeError("budget")
    return dict(
        x=end,
        pre=inc,
        pilot=pilot,
        accepted=accepted,
        exchanges=exchanges,
        budget=used + extra,
    )


def portfolio(m, cid, s):
    arms = [simulate(m, cid, s, k, CUT) for k in ARMS]
    p = arms[0]["pilot"]
    if not all(a["pilot"] == p and a["budget"] == arms[0]["budget"] for a in arms):
        raise ValueError("shared history")
    # A feasible, diverse population can cool. Low diversity triggers a sweep.
    # With no feasible chain, relax early penalties.
    rule = (
        2
        if p["feasible"] == 0
        else (1 if p["unique"] < 12 else (3 if p["acceptance"] > 0.25 else 0))
    )
    return dict(p=p, rule=rule, x=[a["x"] for a in arms])
