"""Strengthen square certificates with edge-disjoint boundaries of odd regions.

Forming the regions uses only signs and square witnesses. Verification instead
reads the published labels and counts the demands on each original boundary.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .audit import PAIRS, Source, array, check, unique
from .squares import evidence as square_evidence


def boundaries(h, v, labels, used):
    """Check a layer in primal edge coordinates, without dual components."""
    check(h.shape == v.shape == labels.shape, "dimensions")
    check(labels.dtype.kind in "iu" and labels.min() >= 0, "labels")
    k = int(labels.max())
    check(0 < k <= labels.size, "region count")
    parity = np.zeros(k + 1, dtype=np.int64)
    extra = np.zeros_like(used)
    for axis, demand in enumerate((h, v)):
        # Horizontal edges separate top/bottom faces, vertical edges left/right.
        other = np.roll(labels, 1, axis=axis)
        diff = labels != other
        check(not np.any(diff & (labels > 0) & (other > 0)), "shared boundary")
        check(not np.any(diff & used[axis]), "edge reuse")
        index = np.maximum(labels[diff], other[diff]).astype(np.int64)
        np.add.at(parity, index, demand[diff].astype(np.int64))
        extra[axis] = diff
    check(np.all(parity[1:] % 2 == 1), "non-odd or missing region")
    return k, used | extra


def initial(h, v, mask):
    """Mark the four edges of each previously verified unit square."""
    s = mask.reshape(h.shape)
    used = np.stack([s | np.roll(s, 1, i) for i in range(2)])
    check(used.sum() == 4 * s.sum(), "square collisions")
    return used


def construct(h, v, mask):
    """The next boundaries may surround earlier regions, but use fresh edges."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    used = initial(h, v, mask)
    grid = np.arange(h.size).reshape(h.shape)
    demand = h ^ np.roll(h, -1, 0) ^ v ^ np.roll(v, -1, 1)
    u = np.tile(grid.ravel(), 2)
    w = np.concatenate([np.roll(grid, 1, i).ravel() for i in range(2)])
    while True:
        hit = used.ravel()
        forced = csr_matrix(
            (np.ones(hit.sum(), np.int8), (u[hit], w[hit])),
            shape=(grid.size, grid.size),
        )
        n, comp = connected_components(forced, directed=False)
        active = np.bincount(comp[demand.ravel() != 0], minlength=n) % 2 == 1
        candidates = np.flatnonzero(active)
        if not len(candidates):
            return
        keys = np.full(n, grid.size)
        np.minimum.at(keys, comp, np.arange(grid.size))
        x, y = comp[u], comp[w]
        edges = active[x] & active[y] & (x != y)
        adj = {i: set() for i in candidates}
        for a, b in zip(x[edges], y[edges]):
            adj[a].add(b)
            adj[b].add(a)
        kept = set()
        for i in sorted(candidates, key=lambda j: (len(adj[j]), keys[j])):
            if not kept.intersection(adj[i]):
                kept.add(i)
        labels = np.zeros(n, int)
        labels[sorted(kept, key=keys.__getitem__)] = np.arange(1, 1 + len(kept))
        region = labels[comp].reshape(h.shape)
        _, used = boundaries(h, v, region, used)
        yield region


def rows(src, generate):
    coords = unique(src.rows("topology_wiring"), lambda r: (r["pair"], int(r["row"])))
    saved = (
        {}
        if generate
        else unique(
            src.rows("topology_regions"),
            lambda r: (r["pair"], int(r["layer"]), int(r["stripe"])),
        )
    )
    for item in square_evidence(src, False):
        pair = item["pair"]
        lines = [coords.pop((pair, i)) for i in range(256)]

        def signs(name):
            return np.unpackbits(
                np.stack([array(r, name, "u1") for r in lines]),
                axis=1,
                bitorder="little",
            )

        h, v = signs("right"), signs("down")
        mask = np.unpackbits(array(item, "selected", "u1"), bitorder="little").astype(
            bool
        )
        used = initial(h, v, mask)
        upper = item["satisfied_upper"]
        if generate:
            layers = list(construct(h, v, mask))
        else:
            layers = []
            while (pair, len(layers) + 1, 0) in saved:
                parts = [
                    array(saved[pair, len(layers) + 1, j], "labels", "<u2")
                    for j in range(8)
                ]
                layers.append(np.stack(parts).reshape(256, 256))
        check(layers, "missing proof")
        for k, layer in enumerate(layers, 1):
            count, used = boundaries(h, v, layer, used)
            upper -= count
            for j, sub in enumerate(np.split(layer, 8)):
                row = dict(
                    pair=pair,
                    layer=k,
                    stripe=j,
                    extra=count,
                    satisfied_upper=upper,
                    labels=sub.astype("<u2").tobytes().hex(),
                )
                if not generate:
                    test = saved.pop((pair, k, j))
                    check(
                        {a: str(b) for a, b in row.items()} == test, "published values"
                    )
                yield row
    check(not coords and not saved, "inventory")


def process(src, save):
    data = list(rows(src, save is not None))
    upper = {r["pair"]: r["satisfied_upper"] for r in data}
    check(set(upper) == set(PAIRS), "pair coverage")
    gaps = []
    total = 0
    for row in src.rows("topology_points"):
        if row["topology"] != "grid":
            continue
        gap = upper[row["pair"]] - int(row["satisfied"])
        check(gap >= 0, "certificate violation")
        total += 1
        if (row["method"], row["clock"], row["cap_ms"]) == (
            "joined",
            "inclusive",
            "2000",
        ):
            gaps.append(gap)
    check(total == 8064 and len(gaps) == 96, "grid snapshots")
    if save is not None:
        with (save / "topology_regions.csv").open(
            "x", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    print("stripes", len(data), "max layers", max(r["layer"] for r in data))
    print("mean forced errors", 131072 - np.mean(list(upper.values())))
    print("mean satisfaction ceiling", 100 * np.mean(list(upper.values())) / 131072)
    print(
        "gap bounds (pp, mean/max)",
        np.mean(gaps) * 100 / 131072,
        max(gaps) * 100 / 131072,
    )
    print("verified", total, "grid snapshots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    process(Source(args.evidence), args.save)
