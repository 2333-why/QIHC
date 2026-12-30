"""Independent inference from the prospective inputs. No solver or model imports."""

from collections import Counter
import json

from .feedback import corrected
from .questions import fields, incidence, payload_of, solve
from .verify import check, index

WRITERS = ("continued", "sft")
SEEDS = range(198201, 198217)
TESTS = ("record_minus_orders", "exact_minus_sft", "record_minus_sft")
FLAGS = ("raw", "late", "native", "explicit", "orders", "faces")
SIGNATURES = ("paid_before", "paid_after", "with_samples")


def graph(r):
    n = int(r["n"])
    data = payload_of(r["question"])
    check(15 <= n <= 24 and "for side labels." in r["question"], "cut question")
    pairs = data["undirected edges"]
    check(
        len(set(map(tuple, pairs))) == len(pairs)
        and all(0 <= i < j < n for i, j in pairs),
        "edge list",
    )
    ideal = incidence("MAXCUT", n, data)
    goals = solve("MAXCUT", n, data)
    check(sorted(goals) == json.loads(r["masks"]), "complete optimum set")

    def cut(x):
        return sum(((x >> i) ^ (x >> j)) & 1 for i, j in pairs)

    check(bool(goals) and {cut(x) for x in goals} == {int(r["opt"])}, "true objective")
    return n, ideal, goals, cut


def writer(r, g, question):
    n, ideal, _, _ = g
    draft = fields(json.loads(r["program"]))
    check(0 < int(r["completion"]) <= 4096 and int(r["prompt"]) > 0, "charged text")
    check(int(r["parsed"]) == int(bool(draft)), "parsed status")
    if not draft:
        kind = "parse"
    elif draft[0] != ideal[0]:
        kind = "variables"
    elif draft[4] or draft[5]:
        kind = "constraints"
    else:
        weights = Counter()
        for i, j, w in draft[3]:
            check(0 <= i < n and 0 <= j < n, "interaction indices")
            if i != j:
                weights[min(i, j), max(i, j)] += w
        kind = (
            "dense"
            if sum(bool(w) for w in weights.values()) == n * (n - 1) // 2
            else None
        )
    if kind is not None:
        draft = fixed = None
    else:
        kind, fixed = corrected(question, draft)
    check(
        r["kind"] == kind
        and int(r["raw_exact"]) == int(draft == ideal)
        and int(r["corrected_exact"]) == int(fixed == ideal),
        "reconstructed cut",
    )
    return draft, fixed


def check_path(r, g, program):
    n, ideal, goals, cut = g
    draft, fixed = program
    valid, exact = int(bool(draft)), int(fixed == ideal)
    check((int(r["valid"]), int(r["exact"])) == (valid, exact), "program and path")
    flags = {k: int(r[k]) for k in FLAGS}
    check(all(0 <= z <= valid for z in flags.values()), "binary counts")
    for arm in ("raw", "late", "native"):
        x, z = r[arm + "_mask"], r[arm + "_cut"]
        check(bool(x) == bool(z) == bool(valid), "path type")
        if valid:
            check(
                0 <= int(x) < 1 << n
                and cut(int(x)) == int(z)
                and int(int(x) in goals) == flags[arm],
                "original-task cut",
            )
    points, orders, faces, record = (
        flags[k] for k in ("explicit", "orders", "faces", "native")
    )
    check(
        max(flags["raw"], flags["late"]) <= points <= orders <= faces
        and record <= faces,
        "cut hull",
    )
    check(not exact or record == faces, "correct score attains hull")
    for k in SIGNATURES:
        check(
            len(r[k]) == 64 * valid and all(c in "0123456789abcdef" for c in r[k]),
            "trace SHA-256",
        )
    w = json.loads(r["witness"])
    check(bool(w) == (record > orders), "presence of witness")
    if w:
        old, draw, lo, hi, y = (
            w["start"],
            w["draw"],
            w["low"],
            w["high"],
            int(r["native_mask"]),
        )
        free = lo ^ hi
        check(1 <= w["step"] <= 37 and 0 <= w["chain"] < 16, "witness location")
        check(
            lo & free == 0
            and all(
                0 <= v < 1 << n and v & ~free == lo
                for v in (old, draw, lo, hi, y, w["prior"])
            ),
            "fixed exterior",
        )
        check(
            (old ^ y) & ~(old ^ draw) == w["unsampled"] != 0
            and all((old ^ a) & ~(old ^ draw) for a in goals),
            "unattainable by an order",
        )
    return record, points, orders, faces


def effects(rows, programs):
    """Keep the two masks paired at graph and seed, then reduce to graph level."""
    groups = sorted({k[0] for k in programs})
    check(
        len(groups) == 72 and len(programs) == 144 and len(rows) == 2304,
        "paired sample",
    )
    vectors = {label: [] for label in TESTS}
    counts = {label: Counter() for label in TESTS}
    for g in groups:
        exact = [int(programs[g, m]["corrected_exact"]) for m in WRITERS]
        a = [rows[g, "continued", str(z)] for z in SEEDS]
        b = [rows[g, "sft", str(z)] for z in SEEDS]
        items = (
            [int(r["native"]) - int(r["orders"]) for r in a],
            [exact[0] - exact[1]],
            [int(x["native"]) - int(y["native"]) for x, y in zip(a, b, strict=True)],
        )
        for k, v in zip(TESTS, items, strict=True):
            vectors[k].append(sum(v) / len(v))
            counts[k].update(v)
    return vectors, counts


def tables(t):
    return (
        index(t("prospective_graphs"), "graph"),
        index(t("prospective_programs"), "graph", "writer"),
        index(t("prospective_paths"), "graph", "writer", "seed"),
        {key[0]: r for key, r in index(t("prospective_tests"), "test").items()},
    )


def audit(t):
    inputs, programs, rows, tests = tables(t)
    vectors, counts = effects(rows, programs)
    check(
        len(inputs) == 72 and vectors.keys() == tests.keys(), "prospective comparisons"
    )
    sizes = Counter()
    goals = 0
    totals = {key: Counter() for key in WRITERS}
    for (gid,), q in inputs.items():
        g = graph(q)
        sizes[q["source"], int(g[0] >= 20)] += 1
        goals += len(g[2])
        check(
            len({int(programs[gid, m]["prompt"]) for m in WRITERS}) == 1,
            "same request cost",
        )
        for tag in WRITERS:
            p = programs[gid, tag]
            models = writer(p, g, q["question"])
            for z in SEEDS:
                r = rows[gid, tag, str(z)]
                a, b, c, d = check_path(r, g, models)
                totals[tag].update(record=a, points=b, orders=c, all=d)
    check(
        sizes == Counter({(k, i): 12 for k in ("MIS", "MVC", "MCP") for i in range(2)}),
        "six balanced strata",
    )
    for test, effect in vectors.items():
        r = tests[test]
        check(
            abs(100 * sum(effect) / len(effect) - float(r["delta_pp"])) < 1e-7,
            "graph average",
        )
        check(
            (counts[test][1], counts[test][-1]) == (int(r["wins"]), int(r["losses"])),
            "paired discordance",
        )
        check(
            (sum(d > 0 for d in effect), sum(d < 0 for d in effect))
            == (int(r["better_graphs"]), int(r["worse_graphs"])),
            "graph directions",
        )
    print("Prospective 72 graph optima", goals)
    for k, v in totals.items():
        print(
            "Cuts",
            k,
            "points / orders / all / record",
            v["points"],
            v["orders"],
            v["all"],
            v["record"],
        )
