"""Stress-test delayed control using only the sealed eight-lane records.

This is descriptive. No resampling, tuning, new trajectories or new requests.
All arithmetic for comparing policies is integral, including class averages.
"""

import argparse
from itertools import product
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .audit import integrity, need, rows, PANEL, PORTS, SEEDS
from .report import hashfile
from .design import sealed

LANES = np.arange(8)
A = np.array(list(product(range(3), repeat=8)), np.int32)
COUNTS = np.stack([(A == j).sum(1) for j in range(3)], axis=1)
CLASSES, GROUPS, SIZES = np.unique(
    COUNTS, axis=0, return_inverse=True, return_counts=True
)
GROUPS = GROUPS.reshape(-1)
SCALE = math.lcm(*map(int, SIZES))
HALVES = (A[:, :4] == A[:, 0, None]).all(1) & (A[:, 4:] == A[:, 4, None]).all(1)


def lane_max(log, b, m):
    need(
        log.ndim == 5
        and log.shape[0] == 3
        and log.shape[2:] == (2, 2, 8)
        and len(log[0]) >= 2
        and 0 < b < m,
        "traces",
    )
    need(
        log.min() >= 0
        and log.max() <= m
        and (log[:, :, :, 1] >= log[:, :, :, 0]).all(),
        "original units",
    )
    # Include initial and completed steps. The all-zero answer scores 0 and b.
    return np.maximum(log[:, :, :, 1].max(axis=1), np.array([0, b])[None, :, None])


def sweep_values(v):
    # Every score is four times a mean of two rewards, as in trials.csv.
    masks = v.transpose(0, 2, 1)[A, LANES]
    raw = 2 * masks.max(axis=1).sum(axis=1)
    hist = np.zeros(45, dtype=np.int64)
    np.add.at(hist, GROUPS, raw)
    return raw, hist


def integrated_counts(w):
    """Sum the maximum over every allocation in each count class.

    For threshold t, form a polynomial with one factor per lane, with a
    monomial for each law giving value strictly below t. Coefficient (a,b)
    counts assignments to a lanes of law 0 and b of law 1 below t.
    Integrating the complementary count gives the sum of the maxima.
    """
    thresholds = np.unique(w)
    need(thresholds[0] >= 0 and w.shape == (3, 8), "scores")
    poly = np.zeros((len(thresholds), 9, 9), dtype=np.int64)
    poly[:, 0, 0] = 1
    for i in range(8):
        keep = thresholds[:, None] > w[:, i]
        new = poly * keep[:, 2, None, None]
        new[:, 1:, :] += poly[:, :-1, :] * keep[:, 0, None, None]
        new[:, :, 1:] += poly[:, :, :-1] * keep[:, 1, None, None]
        poly = new
    below = poly[:, CLASSES[:, 0], CLASSES[:, 1]]
    need((below >= 0).all() and (below <= SIZES).all(), "coefficient counts")
    widths = np.diff(thresholds, prepend=0)
    return widths @ (SIZES[None, :] - below)


def compatible(v):
    # Two winning lanes may coexist unless they ask the same lane to run
    # two different laws. Enumerating compatible pairs also proves tightness.
    pairs = [(d, i) for d in range(3) for i in range(8)]
    return 2 * max(
        int(v[d, 0, i]) + int(v[e, 1, j])
        for d, i in pairs
        for e, j in pairs
        if i != j or d == e
    )


def policy(v):
    need(v.shape == (3, 2, 8), "lane dimensions")
    raw, hist = sweep_values(v)
    independent = 2 * sum(integrated_counts(v[:, t]) for t in range(2))
    need(np.array_equal(hist, independent), "class sums")
    best = int(raw.max())
    need(best == compatible(v), "pair consistency")
    groups = int(raw[HALVES].max())
    vv = v.reshape(3, 2, 2, 4).max(3)
    mat = 2 * np.maximum(vv[:, None, :, 0], vv[None, :, :, 1]).sum(2)
    need(groups == int(mat.max()), "two batches")
    fixed = int(mat.diagonal().max())
    halves = int(mat[0, 1] + mat[1, 0]) // 2
    known = 2 * int(v[0, 0].max() + v[1, 1].max())
    random = int((hist * (SCALE // SIZES)).max())
    need(
        fixed <= groups <= best
        and halves <= groups
        and fixed * SCALE <= random <= best * SCALE,
        "nested comparisons",
    )
    return dict(
        known=known * SCALE,
        fixed=fixed * SCALE,
        halves=halves * SCALE,
        groups=groups * SCALE,
        random=random,
        any=best * SCALE,
    )


def read_trials(z):
    out = []
    with z.open("scores.bin") as f:
        for r in rows(z, "trials"):
            name = r.pop("graph")
            row = {k: int(a) for k, a in r.items()}
            m = row["m"]
            n = row["rows"]
            need(
                1 < n <= 1 + 128 * 41
                and row["offset"] == f.tell()
                and name == "u%03d" % (len(out) // 3)
                and row["seed"] == SEEDS[len(out) % 3],
                "trial order",
            )
            array = np.frombuffer(f.read(3 * n * 2 * 2 * 8 * 4), "<i4").reshape(
                3, n, 2, 2, 8
            )
            obs = policy(lane_max(array, row["b"], m))
            need(
                all(
                    obs[k] == row[k + "_4"] * SCALE
                    for k in ("known", "fixed", "halves")
                ),
                "primary scores",
            )
            obs.update(early=row["factor4_4"] * SCALE, late=row["late_4"] * SCALE)
            out.append(dict(m=m, **obs))
        need(not f.read(1), "end of scores")
    need(len(out) == 3 * 576, "trial count")
    return out


def compare(values, left, right):
    x = values[left] - values[right]
    total = x.sum(axis=1)
    return dict(
        points=float(np.mean(25 * x / values["m"]) / SCALE),
        links=float(x.mean() / (4 * SCALE)),
        trials=[int((x > 0).sum()), int((x == 0).sum()), int((x < 0).sum())],
        graphs=[
            int((total > 0).sum()),
            int((total == 0).sum()),
            int((total < 0).sum()),
        ],
        strict_all=int((x.min(axis=1) > 0).sum()),
    )


def summarize(observations):
    values = {
        k: np.array([r[k] for r in observations], np.int64).reshape(576, 3)
        for k in observations[0]
    }
    m = values["m"]
    need((m > 0).all() and (m == m[:, :1]).all(), "common denominator")
    rates = {
        k: float(np.mean(25 * v / m) / SCALE) for k, v in values.items() if k != "m"
    }
    differences = {
        a + "-" + b: compare(values, a, b)
        for a in ("early", "known")
        for b in ("groups", "random", "any", "fixed", "halves")
    }
    terms = {
        a + "-" + b: compare(values, a, b)["points"]
        for a, b in [
            ("known", "halves"),
            ("known", "early"),
            ("halves", "late"),
            ("early", "late"),
        ]
    }
    need(
        abs(
            terms["early-late"]
            - (terms["known-halves"] - terms["known-early"] + terms["halves-late"])
        )
        < 1e-10,
        "information decomposition",
    )
    return dict(
        trials=len(observations),
        assignments=len(A),
        classes=len(CLASSES),
        fixed_groups=int(HALVES.sum()),
        totals=rates,
        differences=differences,
        terms=terms,
    )


def main(path, dest):
    with ZipFile(path) as z:
        files = integrity(z)
        need(files["graphs.json"] == PANEL and files["ports.json"] == PORTS, "input")
        data = read_trials(z)
    report = dict(
        source=hashfile(path),
        analysis=hashfile(Path(__file__)),
        results=summarize(data),
    )
    print("ALLOCATIONS", sealed(dest, report), len(data) * len(A))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    main(args.path, args.dest)
