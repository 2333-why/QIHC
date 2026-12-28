"""Hold the sampling path fixed when intervening on the final repair stage."""

import numpy as np
from qihc.generic.bounded import objective, violations
from qihc.generic.factor_search import objective_scale
from qihc.experiment_runtime.pbit_control import seed
from experiments.matched_blocks_v1.masks import linear, jacobi, bijections, independent
from experiments.conditional_search_v1.block import factors, conditional
from experiments.conditional_archive_v1.readout import prefix
from experiments.feedback_blocks_v1.kernel import heat
from experiments.local_probes_v1.control import trial
from experiments.contract_feedback_v1.moves import finish, neighbors, schedule
from experiments.sampler_transfer_v1.search import endpoints


def displaced_prefix(m, fac, params, cid, s, perm):
    """Return the intermediate record before the unchanged suffix in experiment 66."""
    n = len(perm)
    rng = np.random.default_rng(seed(cid, s, "search"))
    mask = np.random.default_rng(seed(cid, s, "free162"))
    scale = objective_scale(m)
    low = min(0.02, 1 / (4 * scale))
    x = rng.integers(0, 2, (16, n))
    record = x
    best = None
    for used in range(16, 1793, 48):
        v = violations(m, record).sum(1)
        f = fac[-1] * objective(m, record) / scale
        i = int(np.lexsort((np.arange(16), f, v))[0])
        if best is None or (v[i], f[i]) < best:
            best = (v[i], f[i])
            inc = record[i].tolist()
        if used == 1792:
            return inc
        free = perm[independent(fac[1], mask.permutation(n))]
        d, dv, dc = jacobi(params, fac, x, free, scale)
        x[:, free] = rng.random(d.shape) < 1 / (
            1 + np.exp(np.clip(d / low ** (used / 2048), -700, 700))
        )
        record = x.copy()
        record[:, free] = np.where(
            (dv == 0) & (dc == 0), x[:, free], (dv < 0) | ((dv == 0) & (dc < 0))
        )


def diverse(m, fac, parents, masks):
    """Group corner evaluations even when the free coordinates vary across parents."""
    u, _, q, b, sign = fac
    lo = np.where(masks, 0, parents)
    hi = np.where(masks, 1, parents)
    a, z = np.split(violations(m, np.vstack([lo, hi]))[:, 1:], 2)
    dv = (z - a) @ u
    dc = sign * (b + lo @ q)
    better = (dv < 0) | ((dv == 0) & (dc < 0))
    return np.where(masks & ((dv != 0) | (dc != 0)), better, parents).astype(int)


def variant(m, fac, params, start, cid, s, op, perm):
    """perm=None gives ten independently sampled valid masks in each batch."""
    x = np.array(start, dtype=int)
    n = len(x)
    cols = np.arange(n)
    seen = set()
    for t, j in enumerate(schedule(op), 1):
        mr = np.random.default_rng(seed(cid, s, "blocks", t))
        k = sum(int(a) << i for i, a in enumerate(x))
        rng = np.random.default_rng(seed(cid, s, "probe141", j, t))
        draws, _ = neighbors(k, n, j, set(seen), rng)
        p = (np.array(draws[:12])[:, None] >> cols) & 1
        y = p[2:]
        if perm is None:
            masks = np.zeros((len(y), n), bool)
            for row in masks:
                row[independent(fac[1], mr.permutation(n))] = True
            y = diverse(m, fac, y, masks)
        else:
            free = perm[independent(fac[1], mr.permutation(n))]
            _, dv, dc = jacobi(params, fac, y, free, objective_scale(m))
            y[:, free] = np.where(
                (dv == 0) & (dc == 0), y[:, free], (dv < 0) | ((dv == 0) & (dc < 0))
            )
        points = np.vstack([p[:2], y])
        i = np.lexsort(
            (
                np.arange(12),
                fac[-1] * objective(m, points),
                violations(m, points).sum(1),
            )
        )[0]
        x = points[i]
        seen.update((points @ (1 << cols)).tolist())
    return x.tolist()


def decide(m, cid, s, base, front):
    same = dict(
        aligned=base,
        front_swap=base,
        end_swap=base,
        both_swap=base,
        diverse=base,
        memory=base,
    )
    if not m:
        return dict(same, pre=None, pre_swap=None), False
    if (
        len(m["variables"]) < 8
        or m["logic"]
        or any((v["lower"], v["upper"]) != (0, 1) for v in m["variables"])
    ):
        a = endpoints(m, "pbit", cid, s)["prefix"]
        return dict(same, pre=a, pre_swap=a), False
    fac = factors(m)
    if np.all(fac[1] | np.eye(len(m["variables"]), dtype=bool)):
        a = heat(m, fac, cid, s, False, True)
        return dict(same, pre=a, pre_swap=a), False
    params = linear(m)
    perm = bijections(fac[1], cid, s)["by_degree"]
    x = prefix(m, fac, cid, s)[0]
    y = displaced_prefix(m, fac, params, cid, s, perm)
    p = trial(m, x, cid, s)
    q = trial(m, y, cid, s)
    a = (p["start"], cid, s, p["rule"])
    b = (q["start"], cid, s, q["rule"])
    if conditional(m, fac, *a)[0] != base or conditional(m, fac, *b)[0] != front:
        raise ValueError("parent mismatch " + cid)
    return (
        dict(
            aligned=base,
            front_swap=front,
            pre=x,
            pre_swap=y,
            end_swap=variant(m, fac, params, *a, perm),
            both_swap=variant(m, fac, params, *b, perm),
            diverse=variant(m, fac, params, *a, None),
            memory=finish(m, *a, True)[0],
        ),
        True,
    )
