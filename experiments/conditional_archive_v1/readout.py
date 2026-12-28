"""Use the corner residuals once. Sample the chain; read out its best conditional completion."""

import numpy as np
from qihc.generic.bounded import objective, violations
from qihc.generic.factor_search import objective_scale
from qihc.experiment_runtime.pbit_control import seed
from experiments.conditional_search_v1.block import independent
from experiments.program_control_v1.policy import after


def corners(m, fac, x, free, scale):
    u, _, q, b, sign = fac
    z = x.copy()
    z[:, free] = 0
    h = z.copy()
    h[:, free] = 1
    v0, v1 = np.split(violations(m, np.vstack([z, h]))[:, 1:], 2)
    dv = (v1 - v0) @ u[:, free]
    dc = sign * (b[free] + z @ q[:, free])
    fields = dc / scale + 3 * ((v1**2 - v0**2) @ u[:, free])
    return fields, dv, dc


def prefix(m, fac, cid, s, metro=False, read=True):
    n = len(m["variables"])
    rng = np.random.default_rng(seed(cid, s, "search"))
    mr = np.random.default_rng(seed(cid, s, "free162"))
    scale = objective_scale(m)
    temp = min(0.02, 1 / (4 * scale))
    x = rng.integers(0, 2, (16, n))
    best = None
    y = x
    for used in range(16, 1793, 48):
        v = violations(m, y).sum(1)
        f = fac[-1] * objective(m, y) / scale
        j = int(np.lexsort((np.arange(16), f, v))[0])
        if best is None or (v[j], f[j]) < best:
            best = (v[j], f[j])
            inc = y[j].tolist()
        if used == 1792:
            return inc, x
        t = temp ** (used / 2048)
        free = independent(fac[1], mr.permutation(n))
        d, dv, dc = corners(m, fac, x, free, scale)
        draws = rng.random(d.shape)
        if metro:
            flip = draws < np.exp(np.minimum(0, -d * (1 - 2 * x[:, free]) / t))
            x[:, free] = np.where(flip, 1 - x[:, free], x[:, free])
        else:
            x[:, free] = draws < 1 / (1 + np.exp(np.clip(d / t, -700, 700)))
        y = x.copy()
        if read:
            y[:, free] = np.where(
                (dv == 0) & (dc == 0), x[:, free], (dv < 0) | ((dv == 0) & (dc < 0))
            )


def finish(m, fac, cid, s, metro):
    x, _ = prefix(m, fac, cid, s, metro)
    return after(m, fac, cid, s, x, False)["program"]
