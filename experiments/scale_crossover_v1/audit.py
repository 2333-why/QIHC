"""Check every bit string, budget, comparison and graph from the six CSVs.

Requires NumPy. Does not load a compiler, a solver or any internal result file.
"""

import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np

from experiments.scale_transfer_v1.audit import Source, sha, check
from experiments.scale_matched_v1.audit import seed, unique
from experiments.scale_topology_v1.audit import array

N, M = 65536, 131072
NAMES = [f"q{i:03}" for i in range(33, 65)]
SEEDS = (701, 809, 907)
PLAIN = ["heat", "metro", "cyclic_heat", "cyclic_metro"]
EXTRA = ["joined", "metro_joined", "cyclic_heat_joined", "cyclic_metro_joined"]
ALL = PLAIN + EXTRA
CHECKS = [
    ("replication", "joined", "cyclic_metro"),
    ("transfer", "cyclic_metro_joined", "cyclic_metro"),
    ("equal_readout", "joined", "cyclic_metro_joined"),
    ("heat_order", "joined", "cyclic_heat_joined"),
    ("metro_order", "metro_joined", "cyclic_metro_joined"),
]


def graphs(src):
    rows = unique(src.rows("crossover_grid"), lambda r: (r["graph"], int(r["row"])))
    for name in NAMES:

        def random(tag):
            key = sha256(f"paired-signed-grid-v1|{name}|{tag}".encode()).digest()[:8]
            return np.random.default_rng(int.from_bytes(key, "little"))

        rr = [rows.pop((name, j)) for j in range(256)]
        v = np.stack([array(r, "vertices", "<u2") for r in rr])
        check(
            v.shape == (256, 256)
            and np.array_equal(v.ravel(), random("labels").permutation(N)),
            "labels",
        )
        w = np.stack(
            [
                np.unpackbits(
                    np.stack([array(r, k, "u1") for r in rr]), axis=1, bitorder="little"
                )
                for k in ["right", "down"]
            ]
        )
        check(
            np.array_equal(
                w, random("signs").integers(2, size=(2, 256, 256), dtype=np.int8)
            ),
            "signs",
        )
        grid = np.column_stack(
            (
                np.tile(v.ravel(), 2),
                np.hstack((np.roll(v, -1, 1).ravel(), np.roll(v, -1, 0).ravel())),
                2 * w.ravel().astype(int) - 1,
            )
        ).astype("<i4")
        grid[:, :2].sort(axis=1)
        code = grid[:, 0].astype(np.int64) * N + grid[:, 1]
        check(len(np.unique(code)) == M and np.all(grid[:, 0] < grid[:, 1]), "grid")
        yield name, sha(grid[np.argsort(code)].tobytes()), grid.T.copy()
    check(not rows, "excess graphs")


def validate_record(row, method, score, first, offset):
    check(
        int(row["cap_ms"]) == 2000 and row["clock"] in ("inclusive", "solver"), "budget"
    )

    def eligible(label, ms, cut):
        t = float(ms)
        value = int(cut)
        check(score(label) == value and value >= score(first), "score")
        check(
            (t == 0 and label == first) or (0 < t and t + offset <= 2000 + 1e-7), "late"
        )
        return label, t, value

    chosen = eligible(row["decision_key"], row["found_ms"], row["cut"])
    other = []
    for tag in ("base_", "pool_"):
        item = [row[tag + k] for k in ("key", "ms", "cut")]
        if method in PLAIN:
            check(not any(item), "extra observer")
        else:
            other.append(eligible(*item))
    if other:
        check(chosen == max(other, key=lambda x: x[2]), "winning parent")
    return chosen[2], other[0][2] if other else chosen[2]


def verify(src):
    masks = {}
    for row in src.rows("crossover_decisions"):
        data = bytes.fromhex(row["packed"])
        k = row["sha256"]
        check(len(data) == 8192 and sha(data) == k and k not in masks, "mask")
        masks[k] = data
    key = lambda r: (r["graph"], int(r["seed"]), r["method"])
    runs = unique(src.rows("crossover_runs"), key)
    points = unique(src.rows("crossover_points"), lambda r: (*key(r), r["clock"]))
    check(len(runs) == 768 and len(points) == 1536, "inventory")
    used = set()
    all_scores = {a: [] for a in ALL}
    side = {a: [] for a in ALL}
    for t, digest, (u, v, w) in graphs(src):
        cache = {}
        neg = int(sum(w < 0))

        def score(k):
            if k not in cache:
                bits = np.unpackbits(
                    np.frombuffer(masks[k], np.uint8), bitorder="little"
                )
                cache[k] = int(w[bits[u] != bits[v]].sum())
                used.add(k)
            return cache[k]

        cores = set()
        for s in SEEDS:
            initial = set()
            order = sorted(ALL, key=lambda a: seed(f"arm|{t}|{s}|{a}"))
            for i, a in enumerate(order, 1):
                row = runs.pop((t, s, a))
                start = row["initial_key"]
                warm, setup, spent = [
                    float(row[k]) for k in ("initial_ms", "setup_ms", "elapsed_ms")
                ]
                cores.add(row["core"])
                initial.add((start, warm))
                check(
                    score(start) == int(row["initial_cut"])
                    and row["graph_sha256"] == digest,
                    "warm",
                )
                check(
                    int(row["order"]) == i
                    and int(row["rng"]) == seed(f"search|{t}|{s}"),
                    "order",
                )
                check(
                    0 <= warm < 2000
                    and setup >= 0
                    and spent >= 2000
                    and int(row["visits"]) > 0,
                    "time",
                )
                calls, merges, gains = [
                    int(row[k]) for k in ("checkpoints", "merges", "joint_wins")
                ]
                check(
                    0 <= gains <= merges and 0 <= calls <= merges <= 9 * calls, "count"
                )
                check((merges == 0) == (a in PLAIN), "observer")
                best = -1
                for c in ("inclusive", "solver"):
                    point = points.pop((t, s, a, c))
                    v1, b1 = validate_record(
                        point, a, score, start, warm + setup if c == "inclusive" else 0
                    )
                    check(
                        v1 + neg == int(point["satisfied"]) and v1 + neg >= best,
                        "metric",
                    )
                    best = v1 + neg
                    if c == "inclusive":
                        all_scores[a].append(best)
                        side[a].append(b1 + neg)
            check(len(initial) == 1, "common start")
        check(len(cores) == 1, "one core per graph")
    check(not points and not runs and used == set(masks), "coverage")
    print(
        "32 fresh graphs, 768 runs, 1536 timed returns,", len(used), "different masks"
    )
    return {a: np.array(all_scores[a]) for a in ALL}, side


def close(row, **fields):
    for name, val in fields.items():
        check(abs(float(row[name]) - val) < 1e-9, "mismatch " + name)


def statistics(src, scores, side):
    summary = unique(src.rows("crossover_summary"), lambda r: r["method"])
    contrast = unique(src.rows("crossover_contrasts"), lambda r: r["contrast"])
    check(set(contrast) == {k for k, _, _ in CHECKS}, "tests")
    for a in ALL:
        diff = scores[a] - np.array(side[a])
        close(
            summary.pop(a),
            quality=np.mean(100 * scores[a] / M),
            extra_edges=diff.mean(),
            extra_wins=np.sum(diff > 0),
        )
    check(not summary, "surplus summaries")
    pvals = []
    for key, left, right in CHECKS:
        row = contrast[key]
        check((row["left"], row["right"]) == (left, right), "comparator")
        gap = scores[left] - scores[right]
        x = 100 * gap.reshape(32, 3).mean(axis=1) / M
        rng = np.random.default_rng(17)
        low, high = np.quantile(
            x[rng.integers(32, size=(5000, 32))].mean(1), [0.025, 0.975]
        )
        null = np.where(rng.integers(2, size=(5000, 32)), x, -x).mean(1)
        p = (1 + np.sum(abs(null) >= abs(x.mean()) - 1e-12)) / 5001
        pvals.append((p, key))
        close(
            row,
            wins=sum(gap > 0),
            ties=sum(gap == 0),
            losses=sum(gap < 0),
            mean_edges=gap.mean(),
            mean=x.mean(),
            lo=low,
            hi=high,
            p=p,
            positive=sum(x > 1e-10),
            tied=sum(abs(x) <= 1e-10),
            negative=sum(x < -1e-10),
        )
    adjusted = 0
    for idx, (p, key) in enumerate(sorted(pvals)):
        adjusted = max(adjusted, min(1, p * (5 - idx)))
        close(contrast[key], holm=adjusted)
    print("all methods and five graph-level contrasts independently verified")


def paired_gains(scores):
    """Descriptive only. Compare separate runs at the same inclusive deadline."""
    return {
        base: scores[augmented] - scores[base]
        for base, augmented in zip(PLAIN, EXTRA, strict=True)
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    src = Source(cli.parse_args().evidence)
    scores, side = verify(src)
    statistics(src, scores, side)
    for method, gain in paired_gains(scores).items():
        print(
            method,
            "paired wins",
            int(sum(gain > 0)),
            "/",
            len(gain),
            "edge gains min/median/max",
            min(gain),
            np.median(gain),
            max(gain),
            "mean pp",
            100 * gain.mean() / M,
        )
