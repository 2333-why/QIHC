"""Numerical conditional updates. No question, reference or task identifier."""

import numpy as np
from experiments.anonymous_program_v1.kernel import spec, factors, prefix, heat
from experiments.conditional_archive_v1.readout import corners
from experiments.conditional_search_v1.block import independent
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import objective, violations
from qihc.generic.factor_search import objective_scale

CHAINS = 16
BUDGET = 112


def check(test, msg):
    if not test:
        raise ValueError(msg)


def aggregate(m, x):
    v = violations(m, x)
    return np.stack([v.sum(1), (v * v).sum(1)], -1)


def objective_increment(f, zero, free):
    _, _, q, b, sign = f
    return sign * (b[free] + zero @ q[:, free])


def probes(m, f, x, free, scale, signs=None):
    """Exact by coordinate or unbiased by simultaneous perturbation.

    The only information on the row values returned by a probe is a pair
    of totals. The objective and the incidence of variables are known.
    """
    touch = np.flatnonzero(f[0][:, free].any(0))
    zero = x.copy()
    zero[:, free] = 0
    cost = objective_increment(f, zero, free)
    diff = np.zeros((*cost.shape, 2))
    n = len(x)
    if signs is None:
        k = max(2, len(touch) + 1)
        points = np.tile(zero, (k, 1, 1))
        points[np.arange(1, 1 + len(touch)), :, free[touch]] = 1
        totals = aggregate(m, points.reshape(-1, x.shape[1])).reshape(k, n, 2)
        if len(touch):
            diff[:, touch, :] = (totals[1:] - totals[0]).transpose(1, 0, 2)
    else:
        check(signs.shape == cost.shape and np.all(abs(signs) == 1), "directions")
        points = np.tile(zero, (2, 1, 1))
        points[0][:, free] = signs < 0
        points[1][:, free] = signs > 0
        totals = aggregate(m, points.reshape(-1, x.shape[1])).reshape(2, n, 2)
        diff[:, touch, :] = signs[:, touch, None] * (totals[1] - totals[0])[:, None, :]
    fields = cost / scale + 3 * diff[:, :, 1]
    return (fields, diff[:, :, 0], cost), points, totals


class Record:
    def __init__(self, m, fac):
        self.m = m
        self.sign = fac[-1]
        self.key = None
        self.x = None

    def keep(self, pts, total=None):
        r = aggregate(self.m, pts)[:, 0] if total is None else total[:, 0]
        f = self.sign * objective(self.m, pts)
        j = int(np.lexsort((np.arange(len(pts)), f, r))[0])
        if self.key is None or (r[j], f[j]) < self.key:
            self.key = (r[j], f[j])
            self.x = pts[j].copy()


def trajectory(m, fac, s, mode):
    check(mode in {"rows", "unit", "random"}, "mode")
    n = len(m["variables"])
    rng = np.random.default_rng(seed("anonymous", s, "search"))
    mask = np.random.default_rng(seed("anonymous", s, "free162"))
    noise = np.random.default_rng(seed("anonymous", s, "probes166"))
    y = x = rng.integers(0, 2, (CHAINS, n))
    scale = objective_scale(m)
    low = min(0.02, 1 / (4 * scale))
    rec = Record(m, fac)
    rec.keep(x)
    count = work = 1
    blocks = tail = multi = 0
    while count < BUDGET:
        remaining = BUDGET - count
        if remaining < 3:
            check(mode == "unit", "remainder")
            for _ in range(remaining):
                alt = y.copy()
                j = int(rng.integers(n))
                alt[:, j] = 1 - alt[:, j]
                rec.keep(alt)
                count += 1
                tail += 1
            break
        temp = low ** (count / 128)
        free = independent(fac[1], mask.permutation(n))
        linked = fac[0][:, free].any(0)
        if mode == "unit" and 2 + int(linked.sum()) > remaining:
            free = free[linked.cumsum() <= remaining - 2]
            linked = fac[0][:, free].any(0)
        check(len(free) > 0, "empty move")
        blocks += 1
        multi += int(linked.sum() >= 2)
        noise_bits = None
        if mode == "random":
            noise_bits = 2 * noise.integers(0, 2, (CHAINS, len(free))) - 1
        triple, pts, totals = probes(m, fac, x, free, scale, noise_bits)
        if mode == "rows":
            exact = corners(m, fac, x, free, scale)
            for a, b in zip(exact, triple, strict=True):
                check(np.array_equal(a, b), "aggregate reconstruction")
            fields, delta, cost = exact
            # The reconstruction is a separate verification at the same state.
            # The original search itself makes two probes and one record query.
            work += len(pts) + 1
            count += 3
        else:
            fields, delta, cost = triple
            count += len(pts) + 1
        x[:, free] = rng.random(fields.shape) < 1 / (
            1 + np.exp(np.clip(fields / temp, -700, 700))
        )
        y = x.copy()
        y[:, free] = np.where(
            (delta == 0) & (cost == 0),
            x[:, free],
            (delta < 0) | ((delta == 0) & (cost < 0)),
        )
        rec.keep(y)
        if mode == "random":
            # Scalars are already in hand. Exact objective scores for the two
            # probed assignments cost no additional residual queries.
            for point, total in zip(pts, totals, strict=True):
                rec.keep(point, total)
    check(count == BUDGET, "budget")
    return rec.x.tolist(), x, (blocks, tail, work if mode == "rows" else count, multi)


def search(program, s):
    m = spec(program)
    f = factors(m)
    dense = bool(np.all(f[1] | np.eye(len(program.linear), dtype=bool)))
    if dense:
        x = heat(m, f, "anonymous", s, False, True)
        return [x, x, x], [0, 0, BUDGET, 0], "dense"
    if not program.rows:
        x, _ = prefix(m, f, "anonymous", s)
        return [x, x, x], [37, 0, BUDGET, 0], "free"
    full, last, (steps, tail, exact_work, multi) = trajectory(m, f, s, "rows")
    target, end = prefix(m, f, "anonymous", s)
    check(
        (steps, tail) == (37, 0) and full == target and np.array_equal(last, end),
        "mismatched reference trajectory",
    )
    if multi == 0:
        return [full, full, full], [37, 0, BUDGET, 0], "single"
    unit, _, (steps, tail, _, _) = trajectory(m, f, s, "unit")
    rnd, _, (rounds, _, _, _) = trajectory(m, f, s, "random")
    check(rounds == 37 and exact_work > BUDGET, "work")
    return [full, unit, rnd], [steps, tail, exact_work, multi], "coupled"
