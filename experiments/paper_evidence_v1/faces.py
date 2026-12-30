"""Check field ablations and exact reachable-set witnesses on a fixed chain."""

from collections import defaultdict
from statistics import median
from .verify import check, index, total


ARMS = ("raw", "late", "native", "common", "full")
COLUMNS = ("valid", "exact", "raw", "late", "explicit", "orders", "faces", "native")
PAIR = ("panel", "id", "seed")
COMPARE = {"field": ("common", "native"), "face": ("explicit", "orders")}


def witness(r, n, goals):
    """Independently recover both optima from the fixed neighbor counts."""
    a, b, lo, hi, old, y, extra = (
        int(r[k])
        for k in ("start", "draw", "low", "high", "prior", "answer", "unsampled")
    )
    check(
        all(0 <= x < 1 << n for x in (a, b, lo, hi, old, y, extra)),
        "witness mask range",
    )
    check(1 <= int(r["step"]) <= 37 and 0 <= int(r["chain"]) < 16, "block location")
    free = lo ^ hi
    varied = a ^ b
    check(
        (lo & free) == 0 and all((x & ~free) == lo for x in (a, b, old, y)),
        "same boundary",
    )
    check((a ^ y) & ~varied == extra != 0, "bit omitted by sampling")
    check(
        y in goals and not any((a ^ g) & ~varied == 0 for g in goals),
        "optimal point outside prefix",
    )
    check(goals.isdisjoint((lo, hi, old, a, b)), "draft points on selected boundary")
    ids, m1, m0 = (
        [int(v) for v in r[k].split()]
        for k in ("indices", "one_neighbors", "zero_neighbors")
    )
    check(ids == [j for j in range(n) if free >> j & 1], "free vertices")
    entries = list(zip(ids, m1, m0, strict=True))
    check(
        all(x >= 0 and z >= 0 and x + z <= n - len(ids) for _, x, z in entries),
        "fixed neighbors",
    )
    fixed = int(r["fixed_edges_cut"])
    check(0 <= fixed <= (n - len(ids)) ** 2 // 4, "fixed crossing edges")

    def best(mask, movable):
        # A 0 bit cuts edges to 1s. A free bit may choose the better side.
        return fixed + sum(
            max(p, q) if movable >> j & 1 else (q if mask >> j & 1 else p)
            for j, p, q in entries
        )

    for k, x in (
        ("start_cut", a),
        ("draw_cut", b),
        ("prior_cut", old),
        ("record_cut", y),
    ):
        check(best(x, 0) == int(r[k]), "witness " + k)
    check(best(a, free) == int(r["record_cut"]), "best completion")
    gains = [abs(p - q) for j, p, q in entries if extra >> j & 1]
    check(
        all(gains) and sum(gains) == int(r["record_cut"]) - int(r["best_order_cut"]),
        "additive cut gain",
    )
    check(
        best(a, varied) == int(r["best_order_cut"]) < best(a, free), "best permutation"
    )


def check_field(f, goals):
    active = int(f["valid"])
    check(int(f["changed"]) == int(f["parallel"]) == active, "block count")
    check((int(f["fields"]) > 0) == bool(active), "field tests")
    check(f["raw_seen"] == f["late_seen"], "same late archive")
    for arm in ARMS:
        hits = []
        for value, score, flag in (
            ("answer", "cut", "hit"),
            ("first", "first_cut", "prefix"),
        ):
            raw, cut, hit = (f[arm + "_" + q] for q in (value, score, flag))
            check(bool(raw) == bool(cut) == bool(active), "parsed run")
            if active:
                check(
                    0 <= int(raw) < 1 << int(f["n"])
                    and 0 <= int(cut) <= int(f["target"]),
                    "cut range",
                )
                check((int(raw) in goals) == (cut == f["target"]), "mask and value")
            check(int(hit) == int(cut == f["target"]), "optimum reached")
            hits.append(int(hit))
        check(max(hits) <= int(f[arm + "_seen"]) <= active, "within archive")


def check_totals(t, fields, faces):
    targets = index(t("field_totals"), "panel", "stream", "arm")
    reach = index(t("face_totals"), "panel", "stream")
    check(len(targets) == 20 and len(reach) == 4, "scope")
    for panel in ("new", "paired"):
        for stream, seeds in (
            ("original", {17, 29, 43}),
            ("repeat", set(range(198101, 198117))),
        ):
            a = [
                x
                for x in fields.values()
                if (x["panel"], x["stream"]) == (panel, stream)
            ]
            b = [
                x
                for x in faces.values()
                if (x["panel"], x["stream"]) == (panel, stream)
            ]
            graphs = {r["graph"] for r in a}
            check(
                len(a) == len(b) == len(graphs) * len(seeds) and len(graphs) == 72,
                "cut sample",
            )
            check(
                len(index(a, "graph", "seed")) == len(a)
                and {int(r["seed"]) for r in a} == seeds,
                "cut draws",
            )
            s = reach[panel, stream]
            check(
                int(s["n"]) == len(b)
                and all(total(b, k) == int(s[k]) for k in COLUMNS),
                "face totals",
            )
            for arm in ARMS:
                ref = targets[panel, stream, arm]
                check(int(ref["n"]) == len(a), "field scope")
                for k in (
                    "hit",
                    "seen",
                    "prefix",
                    "valid",
                    "parallel",
                    "fields",
                    "changed",
                ):
                    key = arm + "_" + k if k in ("hit", "seen", "prefix") else k
                    check(total(a, key) == int(ref[k]), "field " + k)
            print(
                "Cuts",
                panel,
                stream,
                "points / orders / record / all",
                *(s[k] for k in ("explicit", "orders", "native", "faces")),
            )


def contrast(row, kind, arm):
    if kind == "field":
        return int(row["full_hit"]) - int(row[arm + "_hit"])
    return int(row["native"]) - int(row[arm])


def audit(t):
    fields = index(t("field_paths"), *PAIR)
    faces = index(t("face_paths"), *PAIR)
    check(fields.keys() == faces.keys() and len(faces) == 2736, "cut run pairing")
    goals = defaultdict(set)
    for r in t("rank_optima"):
        goals[r["panel"].lower(), r["id"]].add(int(r["solution"]))
    charged = index(t("charged_trajectories", family="MAXCUT"), *PAIR)
    witnesses = 0
    examples = []
    for key, r in faces.items():
        f = fields[key]
        g = goals[key[:2]]
        check(
            g and all(f[k] == r[k] for k in ("graph", "stream", "valid")), "cut problem"
        )
        check_field(f, g)
        if r["stream"] == "original":
            old = charged[key]
            for k in ("raw", "full"):
                check(
                    old[k + "_online"] == f[k + "_hit"]
                    and old[k + "_oracle"] == f[k + "_seen"],
                    "historical trials",
                )
            check(old["raw_corrected"] == f["late_hit"], "historical reranking")
        check(
            f["native_first"] == r["answer"]
            and all(r[k] == f[k + "_prefix"] for k in ("raw", "late", "native")),
            "same prefix",
        )
        check(all(r[k] in ("0", "1") for k in COLUMNS), "binary face indicators")
        check(
            max(r["raw"], r["late"])
            <= r["explicit"]
            <= r["orders"]
            <= r["faces"]
            <= r["valid"],
            "nested oracle bounds",
        )
        check(
            r["native"] <= r["faces"]
            and (r["exact"] == "0" or r["native"] == r["faces"]),
            "attainment",
        )
        check(bool(r["step"]) == (r["native"] > r["orders"]), "witness presence")
        if r["step"]:
            witness(r, int(f["n"]), g)
            check(r["record_cut"] == f["target"], "witness objective")
            witnesses += 1
            if r["stream"] == "repeat":
                examples.append(r)
    print("Verified", witnesses, "conditional completions outside all schedules")
    check(
        len(examples) == 95 and all(r["exact"] == "1" for r in examples),
        "exact winning updates",
    )
    graphs = {(r["panel"], r["graph"]) for r in examples}
    stuck = median(int(r["unsampled"]).bit_count() for r in examples)
    gain = median(int(r["record_cut"]) - int(r["best_order_cut"]) for r in examples)
    check((len(graphs), stuck, gain) == (42, 2, 3), "reordered cut comparison")
    print(
        "Winning updates",
        len(examples),
        "graphs",
        len(graphs),
        "median missed bits and edges",
        stuck,
        gain,
    )
    check_totals(t, fields, faces)
    for name, table in (("field", fields), ("face", faces)):
        tests = index(t(name + "_tests"), "panel", "other")
        check(len(tests) == 4, "cut contrasts")
        for panel in ("new", "paired"):
            for arm in COMPARE[name]:
                test = tests[panel, arm]
                d = [
                    contrast(x, name, arm)
                    for x in table.values()
                    if x["panel"] == panel and x["stream"] == "repeat"
                ]
                check(
                    len(d) == int(test["n"]) and int(test["graphs"]) == 72,
                    "cut denominator",
                )
                check(
                    (d.count(1), d.count(-1))
                    == (int(test["wins"]), int(test["losses"])),
                    "cut wins",
                )
                check(
                    abs(100 * sum(d) / len(d) - float(test["delta_pp"])) < 1e-8,
                    "cut gain",
                )
