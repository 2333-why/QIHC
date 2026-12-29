"""Three observers on a single heat-bath path, plus matched proposal controls."""

import numpy as np
from experiments.target_teacher_v1.probe import (
    K,
    STEPS,
    SEEDS,
    missing,
    scoring,
    ordered,
    discordant,
    verify,
    make_order,
    seed,
    require,
)

ARMS = ("last", "visited", "all", "uniform", "greedy", "metro")


def collect(d, g, rows, observed):
    by = {}
    both = []
    changed = d["objective"] != g["objective"]
    for x, a, v in observed:
        z = v.sum(1)
        if changed:
            both.append(x[(a == 0) & (z == 0)])
        valid = (a == 0) & (z == 1)
        if valid.any():
            for idx, u in zip(v[valid].argmax(1), x[valid], strict=True):
                by.setdefault(rows[idx], u.copy())
    out = [
        dict(
            kind="feasibility",
            x=x.tolist(),
            candidate_feasible=True,
            correct_feasible=False,
        )
        for _, x in sorted(by.items())
    ]
    if both:
        xy = np.vstack(both)
        if len(xy) > 1:
            ij = discordant(ordered(g, xy), ordered(d, xy))
            if ij is not None:
                out.append(make_order(g, d, xy[ij[0]], xy[ij[1]]))
    for c in out:
        verify(d, g, c)
    return out


def labels(d, g, cid, s, mode):
    n = len(d["variables"])
    rows = missing(d, g)
    sel = np.full(K, -1, dtype=int)
    rnd = np.random.default_rng(seed(cid, s, "states"))
    flip = np.random.default_rng(seed(cid, s, "steps"))
    take = np.random.default_rng(seed(cid, s, "accept"))
    temps = np.geomspace(0.5, 0.1, STEPS)
    proposals = []
    visited = []
    for j in range(STEPS + 1):
        if j == 0 or mode == "uniform":
            y = rnd.integers(2, size=(K, n))
        else:
            y = x.copy()
            cols = flip.random((K, n)).argmax(1)
            y[np.arange(K), cols] ^= 1
        h, a, b = scoring(d, g, rows, y, sel)
        proposals.append((y, a, b))
        if j == 0:
            x, energy, viol, mat = y, h, a, b
        elif mode != "uniform":
            u = take.random(K)
            diff = (h - energy) / temps[j - 1]
            if mode == "heat":
                accept = u < 1 / (1 + np.exp(np.clip(diff, -700, 700)))
            elif mode == "greedy":
                accept = diff <= 0
            elif mode == "metro":
                accept = u < np.exp(np.minimum(-diff, 0))
            else:
                raise ValueError(mode)
            x = np.where(accept[:, None], y, x)
            energy = np.where(accept, h, energy)
            viol = np.where(accept, a, viol)
            mat = np.where(accept[:, None], b, mat)
        if mode == "heat":
            visited.append((x, viol, mat))
    require(sum(len(v[0]) for v in proposals) == 1536, "budget")
    if mode == "heat":
        return {
            k: collect(d, g, rows, z)
            for k, z in (
                ("last", visited[-1:]),
                ("visited", visited),
                ("all", proposals),
            )
        }
    return {mode: collect(d, g, rows, proposals)}


def trial(d, g, cid, s):
    result = {}
    for k in ("heat", "uniform", "greedy", "metro"):
        result.update(labels(d, g, cid, s, k))
    return result
