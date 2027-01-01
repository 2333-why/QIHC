"""Reconstruct the meanings, clauses, exact optimum counts and paired tests from the release."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from experiments.meaning_pair_v1.audit import expected_weights, integrity, rows, need
from qihc.experiment_runtime.paired_audit import check_equal, draw_rows, recalculate

SEEDS = tuple(range(240301, 240317))
ARMS = dict(
    pair=["choice"],
    direct2=["d11", "d10"],
    direct4=["d11", "d10", "d00", "d01"],
    factor2=["P1", "Q1"],
    factor4=["P1", "Q1", "P0", "Q0"],
)
SYSTEMS = (*ARMS, *["base_" + k for k in ARMS], "blind", "first", "reverse")
ALL = (*SYSTEMS, "known", "program", "raw")
PANEL = "baa0b8e1b62dabcaf41e8602afea880ad1c24ffc35f6ea49c6ffc38c46e244ae"
TOKENS = r"\b(red|blue|black|white|east|west|high|low|hot|cold|up|down)\b"


def optimum(n, edges):
    """Max-plus elimination with multiplicities, independent of the stored solutions."""
    uv = np.array([[0, 1], [1, 0]], np.int64)
    factors = [((a, b), uv, np.ones((2, 2), np.int64)) for a, b in edges]
    nodes = set(range(n))
    while nodes:

        def scope(i):
            return set().union(*(s for s, _, _ in factors if i in s)) | {i}

        i = min(nodes, key=lambda u: (len(scope(u)), u))
        labels = tuple(sorted(scope(i)))
        score = np.zeros((2,) * len(labels), np.int64)
        count = np.ones_like(score)
        nxt = []
        for s, V, C in factors:
            if i not in s:
                nxt.append((s, V, C))
                continue
            view = tuple(2 if u in s else 1 for u in labels)
            score += V.reshape(view)
            count *= C.reshape(view)
        axis = labels.index(i)
        best = score.max(axis=axis, keepdims=True)
        hit = (count * (score == best)).sum(axis=axis)
        nxt.append((tuple(u for u in labels if u != i), best.squeeze(axis=axis), hit))
        factors = nxt
        nodes.remove(i)
    return sum(int(v) for _, v, c in factors), math.prod(int(c) for _, v, c in factors)


def objective(x, edges):
    return sum(((x >> u) ^ (x >> v)) & 1 for u, v in edges)


def interpret(q):
    lines = q.splitlines()
    spec = json.loads(lines[1])
    h = sum(1 << i for i in spec["type Q"])
    one, first = {}, {}
    for line in lines[3:5]:
        g = re.search(r"\b([PQ])\b", line)[1]
        a, b = re.findall(TOKENS, line)
        settings = re.findall(r"\b(zero|one)\b", line)
        if not settings and "Otherwise" not in line:
            raise ValueError("Missing condition")
        need(settings in (["zero"], ["one", "zero"], ["zero", "one"]), "clause")
        one[g] = a if settings[0] == "one" else b
        first[g] = a
    words = sorted(set(re.findall(TOKENS, q)))
    need(len(words) == 2 and set(one) == {"P", "Q"}, "states")
    return (
        h,
        int(one["P"] != one["Q"]),
        int(first["P"] != first["Q"]),
        words,
        spec["undirected edges"],
    )


def readouts(r, queries, words, first):
    need(
        set(queries) == set(ARMS["direct4"] + ARMS["factor4"] + ["choice"]), "query set"
    )
    for name, x in queries.items():
        need(
            x["content"].startswith(r["question"] + "\n")
            and int(x["prompt"]) > 0
            and x["output"] == "1",
            "prompt",
        )
        suffix = x["content"][len(r["question"]) :]
        if name == "choice":
            options = re.findall(r"[AB]\. (same|different)\n", suffix)
            need(
                sorted(options) == ["different", "same"]
                and options.index("same") == int(r["order"]),
                "options",
            )
            expected = ["A", "B"]
        else:
            given = re.findall(r"type ([PQ]) switch is set to (zero|one)", suffix)
            expected = ["same", "different"] if name[0] == "d" else words
            key = ("d" if len(given) == 2 else given[0][0]) + "".join(
                str(int(t == "one")) for g, t in given
            )
            need(
                key == name
                and (len(given) == 1 or [x[0] for x in given] == ["P", "Q"]),
                "settings",
            )
        need([x["left"], x["right"]] == expected, "candidates")
    for method, asked in ARMS.items():
        need(
            int(r[method + "_prompt"]) == sum(int(queries[q]["prompt"]) for q in asked)
            and int(r[method + "_output"]) == len(asked),
            "count tokens",
        )
    need(
        0 < int(r["full_output"]) <= 4096 and int(r["full_prompt"]) > 0, "full request"
    )
    out = dict(blind=0, first=first)
    for tag, prefix in [("base", "base_"), ("fresh", "")]:
        margin = {
            k: float(v[tag + "_right"]) - float(v[tag + "_left"])
            for k, v in queries.items()
        }
        need(all(map(math.isfinite, margin.values())), "nonfinite")
        out[prefix + "pair"] = int(margin["choice"] > 0) ^ int(r["order"])
        out[prefix + "direct2"] = int(margin["d11"] > margin["d10"])
        out[prefix + "direct4"] = int(
            margin["d11"] + margin["d00"] > margin["d10"] + margin["d01"]
        )
        out[prefix + "factor2"] = int((margin["P1"] > 0) ^ (margin["Q1"] > 0))
        out[prefix + "factor4"] = int(
            (margin["P1"] > margin["P0"]) ^ (margin["Q1"] > margin["Q0"])
        )
    out["reverse"] = 1 - out["factor4"]
    need(out == {a: int(r[a + "_bit"]) for a in SYSTEMS}, "language decision")
    return out


def examine(z, graphs, targets):
    prompts = defaultdict(dict)
    for v in rows(z, "queries"):
        d = prompts[v["request"]]
        need(v["query"] not in d, "duplicate query")
        d[v["query"]] = v
    pairs = defaultdict(dict)
    items = {}
    for r in rows(z, "requests"):
        name, k = r["graph"], r["request"]
        g = graphs[name]
        h, t, first, words, e = interpret(r["question"])
        need(
            k not in items
            and e == g["edges"]
            and t not in pairs[name]
            and t == int(r["opposite"]),
            "request",
        )
        need(
            int(r["group"]) == h
            and objective(h, e) % 2 == 1
            and g["n"] <= 4 * h.bit_count() <= 3 * g["n"],
            "group",
        )
        need(int(r["equivalent"]) == expected_weights(r, g, h, t), "program")
        guesses = readouts(r, prompts[k], words, first)
        items[k] = name, h, t, guesses
        pairs[name][t] = r
    need(
        set(items) == set(prompts) and len(items) == 1152 and set(pairs) == set(graphs),
        "templates",
    )
    for i, name in enumerate(sorted(graphs)):
        g = graphs[name]
        need(
            int(g["n"]) in (15, 21, 27)
            and g["density"] in (0, 1)
            and 0 <= g["wording"] <= 3,
            "cell",
        )
        v, n = optimum(g["n"], g["edges"])
        masks = targets[name]
        need(
            len(masks) == len(set(masks)) == n
            and all(
                0 <= x < 2 ** g["n"] and objective(x, g["edges"]) == v for x in masks
            ),
            "every optimum",
        )
        a, b = pairs[name][0], pairs[name][1]
        need(
            v == int(a["optimum"]) == int(b["optimum"])
            and a["group"] == b["group"]
            and a["order"] == b["order"]
            and a["question"] != b["question"]
            and Counter(a["question"]) == Counter(b["question"]),
            "pair",
        )
        for q, x in prompts[a["request"]].items():
            y = prompts[b["request"]][q]
            need(
                x["prompt"] == y["prompt"]
                and Counter(x["content"]) == Counter(y["content"]),
                "lexical pair",
            )
        need(
            a["full_prompt"] == b["full_prompt"]
            and Counter(a["general"]) == Counter(b["general"]),
            "full length",
        )
    return items, pairs


def verify_trials(z, graphs, items, targets):
    lookup = {name: i for i, name in enumerate(sorted(graphs))}
    all_hits = {a: np.full((576, 2, 16), -1, dtype=np.int64) for a in ALL}
    known = {}
    for r in rows(z, "decisions"):
        k = r["request"]
        name, h, t, guesses = items[k]
        i = lookup[name]
        j = SEEDS.index(int(r["seed"]))
        need(
            r["graph"] == name
            and t == int(r["opposite"])
            and all_hits["known"][i, t, j] < 0,
            "unique trials",
        )
        g = graphs[name]
        v = int(r["optimal"])
        y = int(r["known_mask"]) ^ (h if t else 0)
        need(known.setdefault((i, j), y) == y, "shared solver")
        for a, d in all_hits.items():
            value = r[a + "_mask"]
            if not value:
                need(a in ("raw", "program") and not r[a + "_score"], "missing")
                hit = 0
            else:
                x = int(value)
                need(0 <= x < 2 ** g["n"], "range")
                if a in guesses:
                    need(x == y ^ (h if guesses[a] else 0), "decoding")
                display = x ^ (h if t else 0)
                score = objective(display, g["edges"])
                hit = int(display in targets[name])
                need(
                    score == int(r[a + "_score"])
                    and hit == int(score == v)
                    and score <= v,
                    "true score",
                )
            need(hit == int(r[a + "_hit"]), "hit")
            d[i, t, j] = hit
    need(all(np.all(a >= 0) for a in all_hits.values()), "all trials")
    return all_hits


def verify_stats(graphs, pairs, hits, stats):
    names = sorted(graphs)
    strata = defaultdict(list)
    form = []
    for i, name in enumerate(names):
        g = graphs[name]
        strata[g["n"], g["density"], g["wording"]].append(i)
        form.append(g["wording"])
    need(len(strata) == 24 and {len(a) for a in strata.values()} == {24}, "strata")

    def col(f):
        return np.array([[int(pairs[g][j][f]) for j in (0, 1)] for g in names])

    first = col("first_bit")
    need(
        all(first[g, 0].sum() == 12 for g in strata.values())
        and (first.sum(1) == 1).all(),
        "first word placebo",
    )
    detail = {}
    for a, x in hits.items():
        v = detail[a] = dict(
            hits=x.sum(),
            percent=x.mean() * 100,
            both=(x[:, 0] * x[:, 1]).sum(),
            by_meaning=x.sum((0, 2)),
            by_order=[x[first[:, 0] == j].sum() for j in range(2)],
            by_wording=[x[np.array(form) == w].sum() for w in range(4)],
        )
        if a in SYSTEMS:
            code = col(a + "_bit")
            good = code == np.array([0, 1])
            need(np.array_equal(x[good], hits["known"][good]), "correct interpretation")
            lost = hits["known"][~good].sum()
            accidental = x[~good].sum()
            need(hits["known"].sum() - x.sum() == lost - accidental, "decomposition")
            v.update(
                correct=good.sum(),
                pairs=good.all(1).sum(),
                switches=(code[:, 0] != code[:, 1]).sum(),
                lost=lost,
                accidental=accidental,
            )
    need(
        stats["templates"] == 576
        and stats["requests"] == 1152
        and stats["trials"] == 18432,
        "counts",
    )
    check_equal(detail, stats["totals"], "totals")
    check_equal(
        {k: col(k).sum(0) for k in ["parsed", "usable", "equivalent"]},
        stats["programs"],
        "programs",
    )
    p = {k: x.reshape(576, -1) * 100.0 for k, x in hits.items()}
    a, b = p["factor4"], p["factor2"]
    delta = dict(
        above_half=a - 50,
        full=a - p["program"],
        direct4=a - p["direct4"],
        complement=a - b,
        direct2=b - p["direct2"],
        full2=b - p["program"],
    )
    check_equal(recalculate(delta, strata, 153), stats["tests"], "tests")
    base = col("full_prompt") + col("full_output")
    draws = np.concatenate(list(draw_rows(strata, np.random.default_rng(153), 10000)))
    ref = base.sum(1)[draws].sum(1)
    for k in ("full", *ARMS):
        i, o = col(k + "_prompt"), col(k + "_output")
        total = i + o
        pct = 100 * (1 - total.sum(1)[draws].sum(1) / ref)
        check_equal(
            dict(
                prompt=i.sum(),
                output=o.sum(),
                total=total.sum(),
                mean=total.mean(),
                fewer=(total < base).sum(),
                saving=100 * (1 - total.sum() / base.sum()),
                ci=np.quantile(pct, [0.025, 0.975]),
            ),
            stats["cost"][k],
            k,
        )


def audit(path):
    with ZipFile(path) as z:
        hashes = integrity(z)
        need(hashes["graphs.json"] == PANEL, "underlying graphs")
        graphs = json.loads(z.read("graphs.json"))
        opt = json.loads(z.read("optima.json"))
        need(len(graphs) == 576 and set(graphs) == set(opt), "panel")
        items, pairs = examine(z, graphs, opt)
        print("OPTIMA", sum(len(v) for v in opt.values()), flush=True)
        hits = verify_trials(z, graphs, items, {k: set(v) for k, v in opt.items()})
        verify_stats(graphs, pairs, hits, json.loads(z.read("summary.json")))
        print("VERIFIED", len(items), len(items) * 9 * 2, len(items) * 16, len(hits), 6)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("data", type=Path)
    audit(arg.parse_args().data)
