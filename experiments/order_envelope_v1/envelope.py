"""Every serialization lies in the old-to-new binary box, including its best corner."""

import numpy as np
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import objective, violations
from qihc.generic.factor_search import objective_scale
from experiments.conditional_archive_v1.readout import corners, independent, after
from experiments.contract_feedback_v1.archive import require
from experiments.readout_cost_v1.run import eligible
from experiments.feedback_blocks_v1.kernel import heat, factors

LABELS = ("sampled", "ordered", "conditional")


def choose(old, new, dv, dc, p):
    tied = (dv == 0) & (dc == 0)
    pref = (dv < 0) | ((dv == 0) & (dc < 0))
    full = np.where(tied, new, pref)
    ordered = np.where(old != new, full, new)
    wrong = (~tied) & (old != pref)
    prob = np.where(pref, p, 1 - p)
    risk = 1 - np.prod(np.where(wrong, prob, 1.0), axis=1)
    event = (wrong & (old == new)).any(axis=1)
    return ordered, full, event, risk


def envelope(cid, s, m=None, adj=None):
    cover = adj is not None
    fac = None if cover else eligible(m)
    require(cover or fac is not None, "supported block")
    n = len(adj) if cover else len(m["variables"])
    rng = np.random.default_rng(seed(cid, s, "search"))
    mask = np.random.default_rng(seed(cid, s, "free162"))
    scale = n if cover else objective_scale(m)
    temp = min(0.02, 1 / (4 * scale))
    x = rng.integers(0, 2, (16, n))
    aa = adj != 0 if cover else fac[1]

    def losses(z):
        if cover:
            comp = 1 - z
            return ((comp @ adj) * comp).sum(axis=1) // 2, z.sum(axis=1)
        return violations(m, z).sum(axis=1), fac[-1] * objective(m, z)

    def observe(z):
        v, f = losses(z)
        v, f = v.reshape(3, 16), f.reshape(3, 16)
        require(
            np.all((v[1:] < v[:-1]) | ((v[1:] == v[:-1]) & (f[1:] <= f[:-1]))),
            "step order",
        )
        for k, key in enumerate(LABELS):
            i = int(np.lexsort((np.arange(16), f[k], v[k]))[0])
            new = (float(v[k, i]), float(f[k, i]))
            if key not in best or new < best[key]:
                best[key] = new
                inc[key] = z[k * 16 + i].tolist()
        require(best["conditional"] <= best["ordered"] <= best["sampled"], "prefix")
        return (v[2] < v[1]) | ((v[2] == v[1]) & (f[2] < f[1]))

    best, inc = {}, {}
    observe(np.vstack([x, x, x]))
    events = 0
    risk = 0.0
    for j in range(37):
        free = independent(aa, mask.permutation(n))
        if cover:
            dv = -((1 - x) @ adj[:, free])
            dc = np.ones_like(dv)
            fields = 1 / n + 3 * dv
        else:
            fields, dv, dc = corners(m, fac, x, free, scale)
        t = temp ** ((16 + 48 * j) / 2048)
        p = 1 / (1 + np.exp(np.clip(fields / t, -700, 700)))
        new = rng.random(fields.shape) < p
        seq, y, strict, chance = choose(x[:, free], new, dv, dc, p)
        x[:, free] = new
        z = np.tile(x, (3, 1))
        z[16:32, free] = seq
        z[32:, free] = y
        require(np.array_equal(observe(z), strict), "strictness")
        events += int(strict.sum())
        risk += float(chance.sum())
    return dict(
        pre=inc,
        transition_wins=events,
        expected=risk,
        extra=best["conditional"] < best["ordered"],
        recover=best["ordered"] < best["sampled"],
    )


def solve(m, cid, s, existing):
    if eligible(m) is None:
        require(existing["conditional"] == existing["sampled"], "fallback")
        pre = existing["conditional"]
        if (
            m
            and len(m["variables"]) >= 8
            and not m["logic"]
            and all((v["lower"], v["upper"]) == (0, 1) for v in m["variables"])
        ):
            pre = heat(m, factors(m), cid, s, False, True)
        return dict(
            pre={a: pre for a in LABELS},
            final={a: existing["conditional"] for a in LABELS},
            eligible=False,
        )
    trial = envelope(cid, s, m=m)
    post = {}
    final = {}
    for a, v in trial["pre"].items():
        if tuple(v) not in post:
            post[tuple(v)] = after(m, eligible(m), cid, s, v, False)["program"]
        final[a] = post[tuple(v)]
        if a in existing:
            require(final[a] == existing[a], "terminal reproduction " + cid)
    return dict(**trial, final=final, eligible=True)
