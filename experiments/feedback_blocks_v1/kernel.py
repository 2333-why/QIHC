"""Exact simultaneous Gibbs updates conditioned on the complement of an independent set."""

import numpy as np
from qihc.generic.bounded import objective, violations
from qihc.generic.factor_search import objective_scale
from qihc.experiment_runtime.pbit_control import seed
from experiments.conditional_search_v1.block import independent, factors
from experiments.program_control_v1.policy import after


def differences(m, fac, parents, free):
    """Signed energy change from 0 to 1 on every free bit for the frozen boundary."""
    u, _, q, b, sign = fac
    z = parents.copy()
    z[:, free] = 0
    h = z.copy()
    h[:, free] = 1
    v0, v1 = np.split(violations(m, np.vstack([z, h]))[:, 1:], 2)
    return sign * (b[free] + z @ q[:, free]) / objective_scale(m) + 3 * (
        (v1**2 - v0**2) @ u[:, free]
    )


def heat(m, fac, cid, s, block, calibrated):
    n = len(m["variables"])
    rng = np.random.default_rng(seed(cid, s, "search"))
    mask_rng = np.random.default_rng(seed(cid, s, "free162"))
    x = rng.integers(0, 2, (16, n))
    scale = objective_scale(m)
    low = min(0.02, 1 / (4 * scale)) if calibrated else 0.02
    sign = fac[-1]

    def scores(z):
        r = violations(m, z)
        v = r.sum(1)
        f = sign * objective(m, z) / scale
        return v, f, f + 3 * (r * r).sum(1)

    v, f, e = scores(x)
    used = 16
    best = None
    while True:
        i = int(np.lexsort((np.arange(16), f, v))[0])
        if best is None or (v[i], f[i]) < best:
            best = (v[i], f[i])
            point = x[i].tolist()
        if used == 1792:
            break
        t = low ** (used / 2048)
        if block:
            free = independent(fac[1], mask_rng.permutation(n))
            d = differences(m, fac, x, free)
            p = 1 / (1 + np.exp(np.clip(d / t, -700, 700)))
            x[:, free] = rng.random(p.shape) < p
            v, f, e = scores(x)
            used += 48
        else:
            k = int(rng.integers(n))
            proposal = x.copy()
            proposal[:, k] = 1 - x[:, k]
            nv, nf, ne = scores(proposal)
            take = rng.random(16) < 1 / (1 + np.exp(np.clip((ne - e) / t, -700, 700)))
            x[take] = proposal[take]
            v[take], f[take], e[take] = nv[take], nf[take], ne[take]
            used += 16
    return point


def rerun(m, cid, s, original):
    if not m or len(m["variables"]) < 8:
        return dict(single=original, block=original, both=original)
    fac = factors(m)
    dense = bool(np.all(fac[1] | np.eye(len(m["variables"]), dtype=bool)))

    def run(block, cal):
        x = heat(m, fac, cid, s, block, cal)
        return after(m, fac, cid, s, x, False)["program"]

    single = run(False, True)
    return dict(
        single=single,
        block=original if dense else run(True, False),
        both=single if dense else run(True, True),
    )
