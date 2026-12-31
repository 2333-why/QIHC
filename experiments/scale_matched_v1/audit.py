"""Independently replay all scores from anonymous CSVs. Requires NumPy only."""

from collections import defaultdict
from pathlib import Path
import argparse, json, hashlib, random
import numpy as np
from experiments.scale_transfer_v1.audit import (
    Source,
    sha,
    check,
    pinned_inputs,
    evaluate,
)

K = 1024
SEEDS = [101, 211, 307]
CORE = ["sa", "tabu", "burer"]
PACK = ["site_metro", "site_heat", "cyclic_heat", "cyclic_metro"]
MEASURED = ["heat", "metro", *CORE, *PACK]
OUT = MEASURED + ["heat_sample", "metro_sample"]
TIMES = [25, 100, 500, 2000]
CLOCKS = ["solver", "inclusive"]


def seed(text):
    return (
        int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
        & 0x7FFFFFFF
    )


def graphs(src):
    base = pinned_inputs(src)
    links = defaultdict(dict)
    for d in src.rows("matched_matchings"):
        name = d["instance"]
        u, v, w = int(d["u"]), int(d["v"]), int(d["weight"])
        t = name.split("x")[0]
        check((u, v) not in links[name] and base[t][2][u, v] == w, "edge")
        a = json.loads(d["permutation"])
        check(len(a) == K and sorted(a) == list(range(K)), "matching")
        salt = f"E005-1.136|E005-1.139:{t}|1024|{u}|{v}".encode()
        order = list(range(K))
        random.Random(int.from_bytes(hashlib.sha256(salt).digest(), "little")).shuffle(
            order
        )
        check(order == a, "matching seed")
        links[name][u, v] = np.asarray(a, dtype=np.int32)
    check(len(links) == 72, "edge families")
    seen = set()
    for d in src.rows("matched_graphs"):
        name, t = d["instance"], d["template"]
        check(
            t not in seen and name == t + "x1024" and int(d["copies"]) == K,
            "graph label",
        )
        seen.add(t)
        n, m = int(d["vertices"]), int(d["edges"])
        n0, _, weights = base[t]
        check(
            n == K * n0 and m == K * len(weights) and set(weights) == set(links[name]),
            "graph shape",
        )
        ids = np.frombuffer(bytes.fromhex(d["vertex_ids"]), dtype="<u2")
        check(np.array_equal(np.sort(ids), np.arange(n)), "bijection")
        rng = seed(f"vertex|E005-1.139|{t}|1024")
        check(
            np.array_equal(ids, np.random.default_rng(rng).permutation(n)),
            "relabel seed",
        )
        blocks = []
        for (u, v), pi in links[name].items():
            i = ids[u * K : (u + 1) * K]
            j = ids[v * K + pi]
            blocks.append(
                np.column_stack(
                    [np.minimum(i, j), np.maximum(i, j), np.full(K, weights[u, v])]
                )
            )
        e = np.concatenate(blocks).astype("<i4")
        e = e[np.argsort(e[:, 0].astype("int64") * n + e[:, 1])]
        check(sha(e.tobytes()) == d["graph_sha256"], "instance digest")
        yield name, n, e.T
    check(seen == set(base), "coverage")


def unique(rows, key):
    table = {}
    for row in rows:
        label = key(row)
        check(label not in table, "duplicate")
        table[label] = row
    return table


def local_witness(z, n, e, y, cut, model):
    def bits(k):
        b = bytes.fromhex(z[k])
        x = np.unpackbits(np.frombuffer(b, dtype=np.uint8), bitorder="little")
        check(len(x) == 8 * ((n + 7) // 8) and not x[n:].any(), "witness width")
        return x[:n]

    a, b, active = bits("before"), bits("draw"), bits("active").astype(bool)
    u, v, w = e
    moved = a != b
    check(
        not np.any(active[u] & active[v]) and not np.any(moved & ~active),
        "block independence",
    )
    check(
        int(active.sum()) == int(z["width"])
        and bool(active.any()) == (z["kind"] == "block"),
        "active",
    )

    def gains(weight):
        d = (1 - 2 * (a[u] != a[v]).astype(int)) * weight
        return (np.bincount(u, d, minlength=n) + np.bincount(v, d, minlength=n)).astype(
            int
        )

    unit, estimated = gains(1), gains(w)
    choose = active & ((estimated > 0) | ((estimated == 0) & moved))
    check(np.array_equal(a ^ choose, y), "local completion")
    before = int(np.sum(a[u] != a[v]))
    order = before + int(unit[moved & (unit > 0)].sum())
    ideal = before + int(unit[active & (unit > 0)].sum())
    count = int(np.sum(active & ~moved & (unit > 0)))
    check(
        int((b[u] != b[v]).sum()) == int(z["draw_cut"])
        and before == int(z["before_cut"]),
        "endpoint scores",
    )
    check(
        (order, ideal, count)
        == tuple(int(z[k]) for k in ("order_cut", "best_cut", "unchanged")),
        "all prefix score",
    )
    check(ideal >= cut and (ideal > order) == (count > 0), "strictness theorem")
    check(
        order
        <= int(z["through_winner"])
        <= int(z["observed"])
        <= int(z["upper"])
        <= min(len(w), model // int(w.min())),
        "trajectory bounds",
    )
    check(z["stop"] in ("matched", "later", "end"), "replay stop")
    check((z["stop"] == "matched") == (int(z["observed"]) >= cut), "certificate")
    check(
        int(z["upper"])
        == (
            min(len(w), model // int(w.min()))
            if z["stop"] == "matched"
            else int(z["observed"])
        ),
        "conservative bound",
    )


def verify(src):
    witnesses = unique(
        src.rows("matched_witnesses"), lambda z: (z["instance"], int(z["seed"]))
    )
    masks = {}
    for r in src.rows("matched_decisions"):
        b = bytes.fromhex(r["packed"])
        check(sha(b) == r["sha256"] and r["sha256"] not in masks, "decision hash")
        masks[r["sha256"]] = b
    runs = unique(
        src.rows("matched_runs"), lambda z: (z["instance"], int(z["seed"]), z["method"])
    )
    pts = unique(
        src.rows("matched_points"),
        lambda z: (
            z["instance"],
            int(z["seed"]),
            z["method"],
            z["clock"],
            int(z["cap_ms"]),
        ),
    )
    check(len(runs) == 1944 and len(pts) == 19008, "inventory")
    scores = defaultdict(dict)
    used = set()
    for name, n, e in graphs(src):
        cache = {}

        def value(key):
            used.add(key)
            if key not in cache:
                cache[key] = evaluate(masks[key], n, e, True)[:2]
            return cache[key]

        for s in SEEDS:
            trial = name, s
            cmds = {a: runs.pop((name, s, a)) for a in MEASURED}
            check(
                len(
                    {
                        (r["core"], r["initial_key"], r["initial_ms"])
                        for r in cmds.values()
                    }
                )
                == 1,
                "same start",
            )
            ordering = sorted(MEASURED, key=lambda a: seed(f"arm|{name}|{s}|{a}"))
            check(
                all(
                    int(r["order"]) == 1 + ordering.index(a)
                    and int(r["rng"]) == seed(f"search|{name}|{s}")
                    for a, r in cmds.items()
                ),
                "execution order",
            )
            grid = {}
            for a in OUT:
                r = cmds[a.removesuffix("_sample")]
                init, truth = value(r["initial_key"])
                warm, prep = float(r["initial_ms"]), float(r["setup_ms"])
                check(
                    0 <= warm < 25 and prep >= 0 and float(r["elapsed_ms"]) >= 2000,
                    "clocks",
                )
                for c in CLOCKS:
                    previous = init
                    for t in TIMES:
                        x = pts.pop((name, s, a, c, t))
                        found = float(x["found_ms"])
                        offset = warm + prep if c == "inclusive" else 0.0
                        check(
                            0 <= found <= t
                            and (found == 0 or found + offset <= t + 1e-7),
                            "time window",
                        )
                        check(
                            found > 0 or x["decision_key"] == r["initial_key"],
                            "fallback",
                        )
                        model, cut = value(x["decision_key"])
                        check(
                            model == int(x["model_value"])
                            and cut == int(x["cut"])
                            and int(x["initial"]) == truth,
                            "scores",
                        )
                        if (a, c, t) == ("heat", "inclusive", 25):
                            row = witnesses.pop(trial)
                            check(
                                row["decision_key"] == x["decision_key"]
                                and int(row["cut"]) == cut,
                                "returned witness",
                            )
                            y = np.unpackbits(
                                np.frombuffer(masks[x["decision_key"]], dtype=np.uint8),
                                bitorder="little",
                            )[:n]
                            local_witness(row, n, e, y, cut, model)
                        check(model >= previous, "incumbent")
                        previous = model
                        if a.endswith("_sample"):
                            check(
                                model <= grid[a.removesuffix("_sample"), c, t],
                                "completion",
                            )
                        if c == "inclusive":
                            check(model <= grid[a, "solver", t], "time order")
                        grid[a, c, t] = model
                        d = scores[c, t].setdefault(
                            trial, dict(start=truth, m=e.shape[1])
                        )
                        d[a] = cut
    check(not witnesses and not runs and not pts and used == set(masks), "unused data")
    print(
        72, "relabelled graphs,", len(used), "unique decisions, 1944 runs, 19008 points"
    )
    return scores


def summarize(src, scores):
    table = unique(
        src.rows("matched_summary"),
        lambda r: (r["clock"], int(r["cap_ms"]), r["method"]),
    )
    contrasts = {}
    for c in CLOCKS:
        for t in TIMES:
            group = scores[c, t]
            check(len(group) == 216, "seed count")
            g = [group[z] for z in sorted(group)]
            m = np.array([r["m"] for r in g])
            x = {a: np.array([r[a] for r in g]) for a in OUT + ["start"]}
            for name, arms in [
                ("special_best", CORE),
                ("packed_best", PACK),
                ("augmented_best", CORE + PACK),
            ]:
                x[name] = np.max([x[a] for a in arms], axis=0)
            for a, v in x.items():
                row = table.pop((c, t, a))
                check(abs((100 * v / m).mean() - float(row["quality"])) < 1e-9, "mean")
                d = x["heat"] - v
                for field, flag in [
                    ("heat_wins", d > 0),
                    ("heat_losses", d < 0),
                    ("draws", d == 0),
                    ("improved", v > x["start"]),
                ]:
                    check(int(row[field]) == np.sum(flag), "counts")
                if c == "inclusive":
                    contrasts[t, a] = (100 * d / m).reshape(72, 3).mean(axis=1)
    check(not table, "summaries")
    short = contrasts[25, "special_best"]
    return dict(
        special25=short,
        augmented25=contrasts[25, "augmented_best"],
        short_minus_long=short - contrasts[2000, "special_best"],
        completion25=contrasts[25, "heat_sample"],
        metro25=contrasts[25, "metro"],
    )


def tests(src, contrasts):
    results = unique(src.rows("matched_contrasts"), lambda r: r["contrast"])
    check(len(results) == 5, "tests")
    pvals = []
    for test, x in contrasts.items():
        row = results[test]
        check(
            int(row["positive"]) == np.sum(x > 1e-10)
            and int(row["tied"]) == np.sum(abs(x) <= 1e-10)
            and int(row["negative"]) == np.sum(x < -1e-10),
            "sign counts",
        )
        rng = np.random.default_rng(17)
        reps = x[rng.integers(72, size=(5000, 72))].mean(axis=1)
        lo, hi = np.quantile(reps, [0.025, 0.975])
        null = np.where(rng.integers(2, size=(5000, 72)), x, -x).mean(axis=1)
        prob = (1 + np.count_nonzero(abs(null) >= abs(x.mean()) - 1e-12)) / 5001
        for k, v in [("mean", x.mean()), ("lo", lo), ("hi", hi), ("p", prob)]:
            check(abs(float(row[k]) - v) < 1e-9, "statistic")
        pvals.append((prob, test))
    h = 0
    for j, (prob, test) in enumerate(sorted(pvals)):
        h = max(h, min(1.0, prob * (5 - j)))
        check(abs(float(results[test]["holm"]) - h) < 1e-10, "adjustment")
    print("8 groups and five paired contrasts verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    s = Source(p.parse_args().evidence)
    tests(s, summarize(s, verify(s)))
