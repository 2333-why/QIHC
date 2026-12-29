"""Recover support from votes among the distinct rows of a declarative draft."""

from copy import deepcopy
import numpy as np
from qihc.generic.bounded import validate
from experiments.contract_feedback_v1.projection import distance
from .common import relation


def expanded(m, pairs):
    n = len(m["variables"])
    return np.array(
        [[int(i in e) for i in range(n)] for e in sorted(pairs)], dtype=int
    ).reshape(-1, n)


def project(q, m):
    default = (m, m, "none", None)
    if not m or m["logic"] or len(m["constraints"]) < 2:
        return default
    n, direct, inverse = relation(q)
    if (
        n != len(m["variables"])
        or not direct
        or not inverse
        or any(
            (v["lower"], v["upper"], v["name"]) != (0, 1, f"x{i}")
            for i, v in enumerate(m["variables"])
        )
    ):
        return default
    rows = m["constraints"]
    if len({(r["op"], r["rhs"]) for r in rows}) != 1:
        return default
    a = np.asarray([r["a"] for r in rows], dtype=int)
    if not np.isin(a, [0, 1]).all() or not np.all(a.sum(1) == 2):
        return default
    supports = {tuple(np.flatnonzero(r)) for r in a}
    k = len(supports)
    r = len(direct & supports)
    candidates = [expanded(m, p) for p in (direct, inverse)]

    def make(j):
        b = candidates[j]
        if len(b) == len(a) and sorted(a.tolist()) == sorted(b.tolist()):
            return m
        y = deepcopy(m)
        y["constraints"] = [
            dict(id=f"slot_{i}", a=v, op=rows[0]["op"], rhs=rows[0]["rhs"])
            for i, v in enumerate(b.tolist())
        ]
        return validate(y)

    d, e = [distance(a, b) for b in candidates]
    other = m
    if d != e and min(d, e) > 0:
        j = int(d > e)
        if 3 * min(d, e) <= a.sum() + candidates[j].sum():
            other = make(j)
    vote = m
    kind = "none"
    if k >= 3 and 3 * max(r, k - r) >= 2 * k:
        j = int(r < k - r)
        vote = make(j)
        if vote != m:
            kind = ("pairs", "inverse")[j]
    return vote, other, kind, dict(distinct=k, direct=r, distances=[d, e])
