"""Independent NumPy check of the signed-topology evidence, without any optimizer."""

import argparse, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from experiments.scale_transfer_v1.audit import check, sha, Source
from experiments.scale_matched_v1.audit import unique, seed

N, M = 65536, 131072
PAIRS = [f"q{i:03}" for i in range(1, 33)]
SEEDS = [401, 503, 607]
KINDS = ["grid", "shuffle"]
T = [100, 500, 2000]
BASE = ["sa", "tabu", "burer"]
VECTOR = ["site_heat", "site_metro", "cyclic_heat", "cyclic_metro"]
PLAIN = BASE + VECTOR + ["heat", "metro"]
ARCHIVE = ["fixed_side", "joined", "metro_joined", "sa_joined", "greedy"]
ALL = PLAIN + ARCHIVE


def array(r, key, dtype):
    return np.frombuffer(bytes.fromhex(r[key]), dtype=dtype)


def read_pair(src):
    maps = unique(src.rows("topology_wiring"), lambda r: (r["pair"], int(r["row"])))
    graphs = unique(src.rows("topology_graphs"), lambda r: (r["pair"], r["topology"]))
    for name in PAIRS:
        rows = [maps.pop((name, i)) for i in range(256)]
        ids = np.stack([array(r, "vertices", "<u2") for r in rows])
        dest = np.stack([array(r, "destinations", "u1") for r in rows]).astype(np.int32)
        cols = np.arange(256)
        check(
            ids.shape == (256, 256)
            and np.array_equal(np.sort(ids.ravel()), np.arange(N)),
            "labels",
        )
        check(
            np.all(np.sort(dest, axis=1) == cols) and np.all((dest - cols) % 2 == 0),
            "vertical permutations",
        )

        def weights(f):
            b = np.stack([array(r, f, "u1") for r in rows])
            return 2 * np.unpackbits(b, axis=1, bitorder="little").astype(int) - 1

        right, down = weights("right"), weights("down")
        check(
            np.array_equal(np.take_along_axis(down, dest, axis=1), down),
            "weight relabeling",
        )

        def random(tag):
            origin = f"paired-signed-grid-v1|{name}|{tag}".encode()
            return np.random.default_rng(
                int.from_bytes(hashlib.sha256(origin).digest()[:8], "little")
            )

        check(
            np.array_equal(ids.ravel(), random("labels").permutation(N)), "vertex seed"
        )
        check(
            np.array_equal(
                np.stack((right, down)),
                random("signs").integers(2, size=(2, 256, 256), dtype=np.int8) * 2 - 1,
            ),
            "sign seed",
        )
        gen = random("wire")
        for i in range(256):
            for parity in [0, 1]:
                for w in [-1, 1]:
                    loc = np.where((cols % 2 == parity) & (down[i] == w))[0]
                    check(
                        np.array_equal(dest[i, loc], gen.permutation(loc)),
                        "rewiring seed",
                    )
        prev = None
        for k in KINDS:
            r = graphs.pop((name, k))
            check((int(r["n"]), int(r["m"])) == (N, M), "size")
            to = dest if k == "shuffle" else np.broadcast_to(cols, (256, 256))
            squares = int(
                np.count_nonzero(
                    np.isin(np.abs(to - to[:, (cols + 1) % 256]), (1, 255))
                )
            )
            check(squares == int(r["squares"]), "four cycles")
            e = np.stack(
                (
                    np.tile(ids.ravel(), 2),
                    np.hstack(
                        (
                            ids[:, (cols + 1) % 256].ravel(),
                            ids[((cols + 1) % 256)[:, None], to].ravel(),
                        )
                    ),
                    np.hstack((right.ravel(), down.ravel())),
                ),
                axis=1,
            ).astype("<i4")
            e[:, :2].sort(axis=1)
            i = e[:, 0].astype(np.int64) * N + e[:, 1]
            check(len(np.unique(i)) == M and np.all(e[:, 0] < e[:, 1]), "simple graph")
            e = e[np.argsort(i)]
            check(sha(e.tobytes()) == r["graph_sha256"], "input identity")
            deg = np.stack(
                [np.bincount(e[e[:, 2] == w, :2].ravel(), minlength=N) for w in (-1, 1)]
            )
            check(
                np.all(deg.sum(0) == 4) and (prev is None or np.array_equal(deg, prev)),
                "degree and signed degree",
            )
            prev = deg
            neg = int((e[:, 2] < 0).sum())
            check(neg == int(r["negative"]), "signs")
            yield name, k, e.T.copy(), neg
    check(not maps and not graphs, "surplus rows")


def verify(src):
    masks = {}
    for r in src.rows("topology_decisions"):
        b = bytes.fromhex(r["packed"])
        check(
            sha(b) == r["sha256"] and len(b) == 8192 and r["sha256"] not in masks,
            "decision",
        )
        masks[r["sha256"]] = b
    key = lambda x: (x["pair"], x["topology"], int(x["seed"]), x["method"])
    runs = unique(src.rows("topology_runs"), key)
    pts = unique(
        src.rows("topology_points"), lambda r: (*key(r), r["clock"], int(r["cap_ms"]))
    )
    check(len(runs) == 2688 and len(pts) == 16128, "inventory")
    groups = defaultdict(dict)
    used = set()
    for t, k, (u, v, w), neg in read_pair(src):
        cache = {}

        def score(label):
            if label not in cache:
                used.add(label)
                x = np.unpackbits(
                    np.frombuffer(masks[label], np.uint8), bitorder="little"
                )
                cache[label] = int(np.count_nonzero((x[u] != x[v]) == (w > 0))) - neg
            return cache[label]

        for s in SEEDS:
            calls = {a: runs.pop((t, k, s, a)) for a in ALL}
            check(
                len(
                    {
                        (r["core"], r["initial_key"], r["initial_ms"])
                        for r in calls.values()
                    }
                )
                == 1,
                "initial state",
            )
            ordering = sorted(ALL, key=lambda a: seed(f"arm|{t}|{s}|{a}"))
            for a, r in calls.items():
                check(
                    int(r["order"]) == 1 + ordering.index(a)
                    and int(r["rng"]) == seed(f"search|{t}|{s}"),
                    "rng",
                )
                warm, prep = float(r["initial_ms"]), float(r["setup_ms"])
                start = score(r["initial_key"])
                check(
                    0 <= warm < 100 and prep >= 0 and float(r["elapsed_ms"]) >= 2000,
                    "timing",
                )
                prior = {}
                for c in ("solver", "inclusive"):
                    offset = 0.0 if c == "solver" else prep + warm
                    fields = {"decision": start}
                    if a in ARCHIVE:
                        fields.update(base=start, pool=start)
                    for cap in T:
                        x = pts.pop((t, k, s, a, c, cap))
                        check(
                            int(x["initial"]) == start
                            and int(x["satisfied"]) == int(x["cut"]) + neg,
                            "start and offset",
                        )
                        for f in fields:
                            when = float(
                                x["found_ms" if f == "decision" else f + "_ms"]
                            )
                            label = x[f + "_key"]
                            ok = (label == r["initial_key"] and when == 0) or (
                                when > 0
                                and when + offset <= cap + 1e-7
                                and score(label) > start
                            )
                            check(ok, "observation time")
                            cut = int(x["cut" if f == "decision" else f + "_cut"])
                            check(score(label) == cut and cut >= fields[f], "incumbent")
                            if c == "inclusive":
                                check(prior[f, cap] >= cut, "time order")
                            prior[f, cap] = cut
                            fields[f] = cut
                        g = groups[k, c, cap].setdefault(
                            (t, s), dict(start=start + neg)
                        )
                        g[a] = fields["decision"] + neg
                        if a in ARCHIVE:
                            f = "base" if fields["base"] >= fields["pool"] else "pool"
                            check(
                                x[f + "_key"] == x["decision_key"]
                                and x[f + "_ms"] == x["found_ms"],
                                "merged record",
                            )
                            g[a + "_base"] = fields["base"] + neg
                        else:
                            check(not x["base_key"] and not x["pool_key"], "normal arm")
    check(not runs and not pts and used == set(masks), "coverage")
    print(
        "64 graphs, 2688 calls, 16128 timed results,", len(used), "different decisions"
    )
    return groups


def summarize(src, groups):
    stats = unique(
        src.rows("topology_summary"),
        lambda r: (r["topology"], r["clock"], int(r["cap_ms"]), r["method"]),
    )
    by = {}
    for (k, c, d), table in groups.items():
        check(len(table) == 96, "replicates")
        values = [table[t, s] for t in PAIRS for s in SEEDS]
        rows = {a: np.array([v[a] for v in values]) for a in values[0]}
        for field, seq in [("best3", BASE), ("best7", BASE + VECTOR), ("best9", PLAIN)]:
            rows[field] = np.max([rows[name] for name in seq], axis=0)
        for a, x in rows.items():
            gap = rows["joined"] - x
            r = stats.pop((k, c, d, a))
            for key, v in [
                ("quality", (100.0 * x / M).mean()),
                ("wins", np.sum(gap > 0)),
                ("ties", np.sum(gap == 0)),
                ("losses", np.sum(gap < 0)),
                ("mean_edges", gap.mean()),
                ("median_edges", np.median(gap)),
            ]:
                check(abs(float(r[key]) - v) < 1e-9, "summary " + key)
            if c == "inclusive" and d == 2000:
                by[k, a] = (100 * gap / M).reshape(32, 3).mean(axis=1)
    check(not stats and len(groups) == 12, "extra summary")
    e = by["grid", "heat"]
    other = by["shuffle", "heat"]
    return dict(
        grid_heat=e,
        grid_best9=by["grid", "best9"],
        interaction=e - other,
        grid_fixed_side=by["grid", "fixed_side"],
        grid_metro_joined=by["grid", "metro_joined"],
        grid_sa_joined=by["grid", "sa_joined"],
        shuffle_heat=other,
    )


def compare(src, tests):
    rows = unique(src.rows("topology_contrasts"), lambda z: z["contrast"])
    check(set(rows) == set(tests) and len(tests) == 7, "test set")
    values = []
    for name, x in tests.items():
        rng = np.random.default_rng(17)
        lo, hi = np.quantile(
            x[rng.integers(32, size=(5000, 32))].mean(axis=1), [0.025, 0.975]
        )
        z = np.where(rng.integers(2, size=(5000, 32)), x, -x).mean(axis=1)
        p = (1 + np.sum(abs(z) >= abs(x.mean()) - 1e-12)) / 5001
        values.append((p, name))
        for key, v in [
            ("p", p),
            ("mean", x.mean()),
            ("lo", lo),
            ("hi", hi),
            ("positive", sum(x > 1e-10)),
            ("negative", sum(x < -1e-10)),
            ("tied", sum(abs(x) <= 1e-10)),
        ]:
            check(abs(float(rows[name][key]) - v) < 1e-9, "contrast " + key)
    adj = 0.0
    for j, (p, name) in enumerate(sorted(values)):
        adj = max(adj, min(1.0, (7 - j) * p))
        check(abs(float(rows[name]["holm"]) - adj) < 1e-9, "family correction")
    print("12 groups and seven paired contrasts checked")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    src = Source(p.parse_args().evidence)
    compare(src, summarize(src, verify(src)))
