"""Offline identities for two ordinary heat-bath returns, without a new solve.

Use only the inclusive two-second record of each unmodified heat-bath run.
Output columns measure one operation on two finished runs, never a timed arm.
"""

import argparse
import csv
from itertools import combinations
from pathlib import Path
import numpy as np

from .audit import KINDS, N, PAIRS, SEEDS, Source, check, read_pair, sha, unique


def components(n, u, v):
    """Hook larger roots to smaller roots in parallel, then compress paths."""
    roots = np.arange(n)
    while True:
        i, j = roots[u], roots[v]
        take = i != j
        if not np.any(take):
            return roots
        i, j = i[take], j[take]
        np.minimum.at(roots, np.maximum(i, j), np.minimum(i, j))
        while not np.array_equal(roots, roots[roots]):
            roots = roots[roots]


def measure(edges, x, y):
    """Hold one side fixed, optimize the other, and independently rescore."""
    u, v, w = edges
    n = len(x)
    check(x.shape == y.shape == (n,) and n > 0, "parents")
    check(np.isin(x, [0, 1]).all() and np.isin(y, [0, 1]).all(), "bits")
    marks = x != y
    cross = marks[u] != marks[v]
    roots = components(n, u[~cross], v[~cross])
    check(np.array_equal(marks, marks[roots]), "one mark per component")
    check(np.array_equal(roots[u] != roots[v], cross), "bipartite quotient")
    active = roots == np.arange(n)
    a, b = u[cross], v[cross]

    def score(z):
        return int(np.sum(w[z[u] != z[v]], dtype=np.int64))

    def gains(z):
        inc = np.where(z[a] == z[b], w[cross], -w[cross]).astype(np.int64)
        g = np.zeros(n, np.int64)
        np.add.at(g, roots[a], inc)
        np.add.at(g, roots[b], inc)
        return g

    def complete(z, side, g):
        flip = active & (marks == side) & (g > 0)
        return z ^ flip[roots]

    c, d = score(x), score(y)
    out = dict(first_cut=c, second_cut=d)
    g = gains(x)
    choices = []
    for side, name in enumerate(["agree", "differ"]):
        mask = active & (marks == side)
        vals = g[mask]
        p = int(vals[vals > 0].sum())
        neg = int(-vals[vals < 0].sum())
        z = complete(x, side, g)
        inc = score(z) - max(c, d)
        check(p - neg == d - c and inc == min(p, neg), "mixed gain identity")
        check(np.array_equal((x ^ (marks == side)), y if side else 1 - y), "parent")
        out[name + "_components"] = int(mask.sum())
        out[name + "_positive"] = p
        out[name + "_negative"] = neg
        out[name + "_gain"] = inc
        choices.append(z)
    first = int(out["differ_gain"] >= out["agree_gain"])
    z = choices[first]
    g2 = gains(z)
    end = complete(z, 1 - first, g2)
    bonus = score(end) - score(z)
    check(bonus == int(g2[(g2 > 0) & (marks != first)].sum()), "second gain")
    out.update(
        first_side="differ" if first else "agree",
        best_side_gain=score(z) - max(c, d),
        extra_gain=bonus,
        total_gain=score(end) - max(c, d),
    )
    return out


def records(src):
    points = unique(
        (
            r
            for r in src.rows("topology_points")
            if r["method"] == "heat"
            and r["clock"] == "inclusive"
            and int(r["cap_ms"]) == 2000
        ),
        lambda r: (r["pair"], r["topology"], int(r["seed"])),
    )
    check(len(points) == len(PAIRS) * 2 * 3, "ordinary heat-bath parents")
    required = {r["decision_key"] for r in points.values()}
    masks = {}
    for r in src.rows("topology_decisions"):
        key = r["sha256"]
        if key in required:
            b = bytes.fromhex(r["packed"])
            check(sha(b) == key and len(b) * 8 == N and key not in masks, "bits")
            masks[key] = np.unpackbits(np.frombuffer(b, np.uint8), bitorder="little")
    check(set(masks) == required, "mask set")
    for name, k, edges, neg in read_pair(src):
        parents = {s: points.pop((name, k, s)) for s in SEEDS}
        for i, j in combinations(SEEDS, 2):
            p, q = parents[i], parents[j]
            row = measure(edges, masks[p["decision_key"]], masks[q["decision_key"]])
            for r, f in [(p, "first_cut"), (q, "second_cut")]:
                check(row[f] == int(r["cut"]) == int(r["satisfied"]) - neg, "return")
            yield dict(pair=name, topology=k, first_seed=i, second_seed=j, **row)
    check(not points, "unused parent")


def process(source, save=None):
    src = Source(source)
    rows = list(records(src))
    check(len(rows) == 192, "all seed pairs")
    name = "topology_component_gains"
    if save is not None:
        with (save / (name + ".csv")).open("x", encoding="utf-8", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
    else:
        exact = [{k: str(v) for k, v in r.items()} for r in rows]
        check(list(src.rows(name)) == exact, "published gains")
    for k in KINDS:
        take = [r for r in rows if r["topology"] == k]
        print(k, "seed pairs", len(take))
        for col in ("differ_gain", "best_side_gain", "extra_gain", "total_gain"):
            gains = np.array([r[col] for r in take])
            print(col, "positive", np.sum(gains > 0), "mean edges", gains.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    process(args.evidence, args.save)
