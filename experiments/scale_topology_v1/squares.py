"""Verify upper bounds from edge-disjoint frustrated squares on the 32 tori.

The checker needs only NumPy. SciPy is used only to construct new certificates.
A matching in the square conflict graph limits any independent set in it.
Optimality of this packing does not imply tightness for the original cut.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .audit import PAIRS, Source, array, check, unique


def construct(right, down):
    """Return a maximum packing with a matching of complementary size."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    n = len(right)
    check(n >= 4 and n % 2 == 0 and right.shape == down.shape == (n, n), "torus")
    odd = right ^ np.roll(right, -1, axis=0) ^ down ^ np.roll(down, -1, axis=1)
    parity = np.indices((n, n)).sum(0) % 2
    red = np.flatnonzero(odd & (parity == 0))
    blue = np.flatnonzero(odd & (parity == 1))
    at = np.full(n * n, -1, int)
    at[blue] = np.arange(len(blue))
    rows, cols = divmod(red, n)
    # Edges of the conflict graph join two odd squares sharing an edge.
    nbr = np.stack(
        [
            ((rows + dr) % n) * n + (cols + dc) % n
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]
        ],
        axis=1,
    )
    i, slot = np.nonzero(at[nbr] >= 0)
    j = at[nbr[i, slot]]
    graph = csr_matrix((np.ones(len(i), np.int8), (i, j)), shape=(len(red), len(blue)))
    to = maximum_bipartite_matching(graph, perm_type="column")
    start = np.flatnonzero(to >= 0)
    stop = to[start]
    # Alternating reachability from unmatched red vertices.
    seen = to < 0
    reach = np.zeros(len(blue), bool)
    while True:
        reach[j[seen[i]]] = True
        new = start[reach[stop]]
        if np.all(seen[new]):
            break
        seen[new] = True
    take = np.zeros(n * n, bool)
    take[red[seen]] = True
    take[blue[~reach]] = True
    return take, red[start], blue[stop]


def verify(right, down, take, left, other):
    """Reconstruct edge IDs independently, then check all proof conditions."""
    n = len(right)
    count = n * n
    check(n >= 4 and n % 2 == 0 and right.shape == down.shape == (n, n), "dimensions")
    check(take.dtype == bool and take.shape == (count,), "packing mask")
    check(np.isin(right, (0, 1)).all() and np.isin(down, (0, 1)).all(), "demands")
    targets = np.concatenate([right.ravel(), down.ravel()])
    here = np.arange(count)
    below = (here + n) % count
    next_col = (here // n) * n + (here + 1) % n
    sides = np.column_stack([here, below, count + here, count + next_col])
    odd = targets[sides].sum(axis=1) % 2 != 0
    check(odd[take].all(), "even face in packing")
    check(np.unique(sides[take]).size == 4 * take.sum(), "packing shares an edge")
    ends = np.concatenate([left, other]).astype(np.int64)
    check(len(left) == len(other) and np.unique(ends).size == len(ends), "matching")
    check(np.all((ends >= 0) & (ends < count)), "endpoint")
    check(odd[ends].all(), "even match")
    shared = sides[left, :, None] == sides[other, None, :]
    check(np.all(shared.sum(axis=(1, 2)) == 1), "nonadjacent match")
    check(odd.sum() == len(left) + take.sum(), "packing bound")
    return dict(
        frustrated=int(odd.sum()),
        matched=len(left),
        packed=int(take.sum()),
        satisfied_upper=2 * count - int(take.sum()),
    )


def evidence(src, generate):
    coords = unique(src.rows("topology_wiring"), lambda r: (r["pair"], int(r["row"])))
    known = (
        {} if generate else unique(src.rows("topology_squares"), lambda r: r["pair"])
    )
    for pair in PAIRS:
        columns = [coords.pop((pair, i)) for i in range(256)]

        def signs(tag):
            return np.unpackbits(
                np.stack([array(r, tag, "u1") for r in columns]),
                axis=1,
                bitorder="little",
            )

        h, v = signs("right"), signs("down")
        if generate:
            mask, a, b = construct(h, v)
        else:
            item = known.pop(pair)
            mask = np.unpackbits(
                array(item, "selected", "u1"), bitorder="little"
            ).astype(bool)
            a = array(item, "left", "<u2").astype(int)
            b = array(item, "right", "<u2").astype(int)
        values = verify(h, v, mask, a, b)
        row = dict(
            pair=pair,
            **values,
            selected=np.packbits(mask, bitorder="little").tobytes().hex(),
            left=a.astype("<u2").tobytes().hex(),
            right=b.astype("<u2").tobytes().hex(),
        )
        if not generate:
            check({k: str(x) for k, x in row.items()} == item, "published values")
        yield row
    check(not coords and not known, "complete inventory")


def process(src, save):
    rows = list(evidence(src, save is not None))
    upper = {d["pair"]: d["satisfied_upper"] for d in rows}
    check(len(upper) == len(PAIRS), "all grids")
    deficit = []
    total = 0
    for r in src.rows("topology_points"):
        if r["topology"] != "grid":
            continue
        total += 1
        gap = upper[r["pair"]] - int(r["satisfied"])
        check(gap >= 0, "an answer exceeds its upper bound")
        if (
            r["method"] == "joined"
            and r["clock"] == "inclusive"
            and r["cap_ms"] == "2000"
        ):
            deficit.append(gap)
    check(len(deficit) == 96 and total == 8064, "grids and methods")
    if save is not None:
        with (save / "topology_squares.csv").open(
            "x", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    counts = [r["packed"] for r in rows]
    print("packing size min / mean / max", min(counts), np.mean(counts), max(counts))
    print("mean satisfaction ceiling", 100 * np.mean(list(upper.values())) / 131072)
    print(
        "paired completion gap in pp mean / max",
        100 * np.mean(deficit) / 131072,
        100 * max(deficit) / 131072,
    )
    print(total, "grid snapshots checked")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    process(Source(args.evidence), args.save)
