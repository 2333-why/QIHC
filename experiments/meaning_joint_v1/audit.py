"""Independent score audit. Enumerate every pairing instead of weighting a tensor."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from experiments.chain_test_v1.audit import confirm, read, cut, payload_of
from experiments.meaning_pair_v1.audit import integrity, need
from qihc.experiment_runtime.paired_audit import check_equal, recalculate
from .verify_traces import TAGS, FIELDS, SEEDS

TESTS = ("sft", "raw", "sample", "direct4", "late", "adaptive")
METHODS = ("factor4", "factor2", "direct4")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def best(n, edges, negative):
    # Eliminate signed edge factors without introducing helper vertices.
    terms = []
    for k, (u, v) in enumerate(edges):
        v0 = int(k in negative)
        terms.append(((u, v), np.array([[v0, 1 - v0], [1 - v0, v0]], np.int64)))
    todo = set(range(n))
    while todo:

        def union(u):
            return {u}.union(*(s for s, _ in terms if u in s))

        u = min(todo, key=lambda k: (len(union(k)), -k))
        bag = sorted(union(u))
        totals = np.zeros((2,) * len(bag), np.int64)
        keep = []
        for ids, values in terms:
            if u in ids:
                totals += values.reshape(tuple(2 if a in ids else 1 for a in bag))
            else:
                keep.append((ids, values))
        keep.append((tuple(k for k in bag if k != u), totals.max(axis=bag.index(u))))
        terms = keep
        todo.remove(u)
    return sum(int(v) for ids, v in terms)


def original(z):
    confirm(z)
    gs = {r["graph"]: r for r in read(z, "graphs")}
    writers = {}
    cost = Counter()
    for r in read(z, "programs"):
        writers[r["graph"], r["writer"]] = int(r["usable"])
        cost[r["writer"]] += int(r["prompt"]) + int(r["completion"])
    initial = {
        (r["graph"], r["writer"], int(r["seed"])): (
            r["pre_raw_mask"],
            r["pre_full_mask"],
        )
        for r in read(z, "returns")
    }
    need(len(gs) == 576 and len(writers) == 2880 and len(initial) == 46080, "programs")
    return gs, writers, initial, {k: cost[k] / 576 for k in TAGS}


def instructions(z):
    integrity(z)
    scores = {}
    for r in read(z, "queries"):
        if r["id"].startswith("new-"):
            scores[r["id"], r["mode"]] = float(r["fresh_right"]) - float(
                r["fresh_left"]
            )
    table = {}
    cost = Counter()
    for r in read(z, "decisions"):
        k = r["method"]
        if r["arm"] != "new" or r["tag"] != "fresh" or k not in METHODS:
            continue
        idx = r["id"]
        p, q, p0, q0, i, j, l, m = [
            scores[idx, t] for t in ("P1", "Q1", "P0", "Q0", "d11", "d10", "d01", "d00")
        ]
        guess = {
            "factor4": int((p > p0) != (q > q0)),
            "factor2": int((p > 0) != (q > 0)),
            "direct4": int(i + m > j + l),
        }
        need(int(r["pred"]) == guess[k], "recomputed prediction")
        item = int(r["style"]), r["graph"]
        table.setdefault(item, {})[k, int(r["truth"])] = guess[k]
        cost[k] += int(r["input"]) + int(r["output"])
    keys = sorted(table)
    need(Counter(k[0] for k in keys) == dict.fromkeys(range(24), 24), "styles")
    arr = {
        m: np.array([[table[key][m, t] for key in keys] for t in range(2)])
        for m in METHODS
    }
    return arr, {m: v / 1152 for m, v in cost.items()}


def verify_graph(g, r, cert):
    n, e = int(r["n"]), payload_of(r["question"])["undirected edges"]
    need(
        n == g["n"]
        and e == g["edges"]
        and g["question"] == r["question"]
        and int(r["density"]) == g["density"]
        and int(r["wording"]) == g["wording"],
        "graph",
    )
    mixed = set(g["mixed"])
    cycle = set(g["cycle"])
    nodes = Counter(j for i in cycle for j in e[i])
    need(
        len(mixed) == 2 * (len(e) // 4) + 1
        and mixed <= set(range(len(e)))
        and set(nodes.values()) == {2}
        and len(cycle & mixed) % 2 == 1,
        "cycle parity",
    )
    a = best(n, e, set())
    b = best(n, e, mixed)
    x = cert["assignment"]
    need(
        a == cert["same"] == int(r["optimum"])
        and b == cert["opposite"]
        and 0 <= x < 1 << n
        and cut(x, e) + len(mixed) - 2 * cut(x, [e[i] for i in mixed]) == b,
        "maxima",
    )
    return (a, b)


def hit_table(z, gs, old):
    refs = json.loads(z.read("optima.json"))
    original, writers, initial, _ = old
    target = {g: verify_graph(v, original[g], refs[g]) for g, v in gs.items()}
    seen = set()
    hits = {tag: {k: np.zeros((576, 16, 2), np.int8) for k in FIELDS} for tag in TAGS}
    for r in read(z, "answers"):
        name, tag, seed = r["graph"], r["writer"], int(r["seed"])
        k = name, tag, seed
        need(
            k not in seen and initial[k] == (r["raw0"], r["early0"]), "older decisions"
        )
        seen.add(k)
        if not writers[name, tag]:
            need(not any(r[q] for q in FIELDS), "failed draft")
            continue
        g = gs[name]
        i, j = int(name[1:]), seed - 240301
        a, b = target[name]
        e = g["edges"]
        changed = [e[l] for l in g["mixed"]]
        for arm in FIELDS:
            x = int(r[arm])
            u = cut(x, e)
            v = u + len(changed) - 2 * cut(x, changed)
            need(0 <= x < 1 << g["n"] and u <= a and v <= b, "mask scores")
            hits[tag][arm][i, j] = [int(u == a), int(v == b)]
    need(len(seen) == 46080, "settings")
    return hits


def aggregate(hits, arr):
    # Evaluate all 1152 requests explicitly in each graph and seed, independently
    # from the sufficient-statistic representation used in the main report.
    full = hits["fresh"]
    labels = arr["factor4"]

    def choose(out, k0, k1, mode=labels):
        # Return a matrix (576 graphs,16 seeds,24 expression pairs).
        # First form every graph x seed x language pair in blocks of 24 graphs.
        summary = []
        for i in range(0, 576, 24):
            section = slice(i, i + 24)
            arms = []
            for t in (0, 1):
                arms.append(
                    np.where(
                        mode[t][None, None, :],
                        out[k1][section, :, t, None],
                        out[k0][section, :, t, None],
                    )
                )
            summary.append(arms[0] + arms[1])
        return np.concatenate(summary)

    def reduce(q):
        return q.reshape(576, 16, 24, 24).sum(axis=3)

    correct = np.array([[0] * 576, [1] * 576])
    result = {
        ("full" if k == "fresh" else k): reduce(choose(v, "early0", "early1"))
        for k, v in hits.items()
    }
    a = choose(full, "early0", "late01")
    b = choose(full, "late10", "early1")
    result["late"] = reduce(a)
    result["adaptive"] = reduce(np.maximum(a, b))
    for arm in ("sample", "raw"):
        result[arm] = reduce(choose(full, arm + "0", arm + "1"))
    for arm in ("direct4", "factor2"):
        result[arm] = reduce(choose(full, "early0", "early1", arr[arm]))
    result["known"] = reduce(choose(full, "early0", "early1", correct))
    result["known_compiler"] = reduce(
        choose(hits["compiler"], "early0", "early1", correct)
    )
    return result


def audit_stats(gs, results, arr, write, short):
    strata = defaultdict(list)
    for name, g in gs.items():
        strata[g["n"], g["density"], g["wording"]].append(int(name[1:]))
    need(len(strata) == 24 and all(len(x) == 24 for x in strata.values()), "strata")
    total = {k: int(v.sum()) for k, v in results.items()}
    diff = {k: (results["full"] - results[k]) for k in TESTS}
    tests = recalculate({k: v.sum(2) for k, v in diff.items()}, strata, 158)
    ranges = {}
    for k, v in diff.items():
        tests[k]["delta"] *= 100 / 1152
        tests[k]["ci"] = tests[k]["ci"] * (100 / 1152)
        each = v.mean((0, 1)) * (100 / 48)
        low = (each.sum() - each.max()) / 23
        high = (each.sum() - each.min()) / 23
        ranges[k] = [low, high]
    counts = {
        m: np.bincount(2 * bits[0] + bits[1], minlength=4).reshape(2, 2)
        for m, bits in arr.items()
    }
    return dict(
        graphs=576,
        styles=24,
        pairs=576,
        seeds=16,
        decisions=46080,
        denominator=10616832,
        totals=total,
        percent={k: 100 * v / 10616832 for k, v in total.items()},
        tests=tests,
        without_one_style=ranges,
        counts=counts,
        tokens=dict(writer=write, reader=short, full=write["fresh"] + short["factor4"]),
    )


def audit(base, words, joint):
    with ZipFile(base) as z:
        old = original(z)
    with ZipFile(words) as z:
        arr, short = instructions(z)
    with ZipFile(joint) as z:
        integrity(z)
        need(
            json.loads(z.read("parents.json"))
            == {"pbit_chain.zip": sha(base), "pbit_words.zip": sha(words)},
            "parents",
        )
        gs = json.loads(z.read("settings.json"))
        hits = hit_table(z, gs, old)
        values = aggregate(hits, arr)
        computed = audit_stats(gs, values, arr, old[3], short)
        check_equal(computed, json.loads(z.read("summary.json")), "statistics")
    print("VERIFIED", computed["decisions"], computed["denominator"], len(TESTS))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("base", "words", "joint"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    audit(args.base, args.words, args.joint)
