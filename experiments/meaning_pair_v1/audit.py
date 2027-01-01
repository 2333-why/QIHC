"""Validate the two releases without launching a model or using the question generator."""

import argparse
from collections import Counter, defaultdict
import csv
from io import StringIO
import json
import math
import re
from zipfile import ZipFile
import numpy as np

from experiments.chain_witness_v1.audit import integrity, rows, need, signed, route

QUALITIES = ("base", "sft", "fresh", "raw", "program", "blind", "reverse", "known")
TAGS = QUALITIES[:3]


def meaning(text):
    lines = text.splitlines()
    spec = json.loads(lines[1])
    h = sum(1 << i for i in spec["type Q"])
    pattern = r"\b(red|blue|east|west|high|low|hot|cold|black|white|up|down)\b"
    colors = {}
    for line in lines[3:5]:
        g = re.search(r"type ([PQ])\b", line)[1]
        colors[g] = re.findall(pattern, line)
    need(
        set(colors) == {"P", "Q"}
        and set(colors["P"]) == set(colors["Q"])
        and len(set(colors["P"])) == len(colors["P"]) == len(colors["Q"]) == 2,
        "state names",
    )
    return h, int(colors["P"] != colors["Q"]), spec["undirected edges"]


def expected_weights(row, g, h, t):
    _, fixed = signed(row, g)
    _, triples = route(fixed, g)
    return int(
        triples
        == [[i, j, (-1) ** (t * (((h >> i) ^ (h >> j)) & 1))] for i, j in g["edges"]]
    )


def questions(infile, graphs):
    pairs = defaultdict(dict)
    for r in rows(infile, "requests"):
        h, t, e = meaning(r["question"])
        name = r["graph"]
        g = graphs[name]
        n = g["n"]
        need(
            e == g["edges"]
            and int(r["optimum"]) == g["optimum"]
            and h == int(r["group"])
            and int(r["n"]) == n,
            "payload",
        )
        need(
            n <= 4 * h.bit_count() <= 3 * n
            and g["opt"].isdisjoint({x ^ h for x in g["opt"]}),
            "optima disjoint",
        )
        boundary = sum(((h >> i) ^ (h >> j)) & 1 for i, j in e)
        need(boundary % 2 == 1, "parity")
        need(t == int(r["opposite"]) and t not in pairs[name], "interpretation")
        need(expected_weights(r, g, h, t) == int(r["equivalent"]), "objective identity")
        need(r["compact"].startswith(r["question"]), "short prompt")
        labels = re.findall(r"[AB]\. (same|different)\n", r["compact"])
        need(
            sorted(labels) == ["different", "same"]
            and labels.index("same") == int(r["order"]),
            "choice layout",
        )
        for tag in TAGS:
            logits = [float(r[tag + "_" + letter]) for letter in "AB"]
            j = int(r[tag + "_choice"])
            need(
                all(map(math.isfinite, logits)) and j == int(logits[1] > logits[0]),
                "readout",
            )
            need(
                int(r[tag + "_meaning"]) == (labels[j] == "different")
                and int(r[tag + "_correct"])
                == int(labels[j] == ["same", "different"][t]),
                "interpretation choice",
            )
        need(
            int(r["compact_output"]) == 1
            and int(r["full_prompt"]) > 0
            and 0 < int(r["full_output"]) <= 4096,
            "token costs",
        )
        pairs[name][t] = r
    need(set(pairs) == set(graphs) and len(pairs) == 576, "graph set")
    for pair in pairs.values():
        need(set(pair) == {0, 1}, "both requests")
        a, b = pair[0], pair[1]
        need(
            all(
                a[k] == b[k]
                for k in (
                    "graph",
                    "n",
                    "density",
                    "wording",
                    "group",
                    "order",
                    "shard",
                    "full_prompt",
                    "compact_prompt",
                )
            ),
            "fixed quantities",
        )
        need(
            Counter(a["question"].split()) == Counter(b["question"].split())
            and Counter(a["compact"].split()) == Counter(b["compact"].split())
            and Counter(a["general"]) == Counter(b["general"]),
            "word order",
        )
    return pairs


def validate(roots, z, graphs, pairs):
    known = {
        (r["graph"], int(r["seed"])): int(r["full_mask"])
        for r in rows(roots, "returns")
        if r["writer"] == "compiler"
    }
    index = {name: i for i, name in enumerate(sorted(graphs))}
    hits = {m: np.zeros((576, 2, 16), np.int64) for m in QUALITIES}
    done = set()
    for r in rows(z, "decisions"):
        name, t, seed = r["graph"], int(r["opposite"]), int(r["seed"])
        j = index[name]
        p = pairs[name][t]
        g = graphs[name]
        h = int(p["group"])
        need(
            p["request"] == r["request"]
            and (name, t, seed) not in done
            and 0 <= seed - 240301 < 16,
            "trial",
        )
        done.add((name, t, seed))
        original = known[name, seed]
        toggles = {tag: int(p[tag + "_meaning"]) for tag in TAGS}
        toggles.update(blind=0, reverse=1 - toggles["fresh"], known=t)
        for m in QUALITIES:
            x = r[m + "_mask"]
            if m in toggles:
                need(int(x) == original ^ (toggles[m] * h), "stored search")
            if x != "":
                x = int(x)
                need(0 <= x < 1 << g["n"], "mask")
                display = [
                    ((x >> v) & 1) ^ (t if (h >> v) & 1 else 0) for v in range(g["n"])
                ]
                cut = sum(display[i] != display[q] for i, q in g["edges"])
                hit = int(cut == g["optimum"])
                need(
                    cut == int(r[m + "_score"]) <= g["optimum"]
                    and (x ^ h * t in g["opt"]) == bool(hit),
                    "true score",
                )
            else:
                need(
                    m in ("raw", "program")
                    and int(p["usable"]) == 0
                    and r[m + "_score"] == "",
                    "abstention",
                )
                hit = 0
            need(hit == int(r[m + "_hit"]), "hit")
            hits[m][j, t, seed - 240301] = hit
    need(
        len(done) == 18432 and int(hits["blind"].sum(1).max()) <= 1,
        "complete paired panel",
    )
    return hits


def statistics(graphs, pairs, hits, report):
    ids = sorted(graphs)
    group = defaultdict(list)
    for i, k in enumerate(ids):
        group[graphs[k]["cell"]].append(i)
    need(len(group) == 24 and set(map(len, group.values())) == {24}, "strata")
    for m, a in hits.items():
        r = report["totals"][m]
        need(
            a.sum() == r["hits"]
            and int((a.sum(1) == 2).sum()) == r["both"]
            and abs(a.mean() * 100 - r["percent"]) < 1e-9,
            "hit rate",
        )
        need(a.sum((0, 2)).tolist() == r["by_meaning"], "condition")
        need(
            [
                int(
                    a[[j for j, g in enumerate(ids) if graphs[g]["cell"][2] == w]].sum()
                )
                for w in range(4)
            ]
            == r["by_wording"],
            "wording",
        )
        if m in TAGS:
            correct = lambda name, t: int(pairs[name][t][m + "_meaning"]) == t
            both = sum(correct(k, 0) and correct(k, 1) for k in ids)
            successes = sum(correct(k, t) for k in ids for t in (0, 1))
            changes = sum(
                pairs[k][0][m + "_choice"] != pairs[k][1][m + "_choice"] for k in ids
            )
            need(
                (both, successes, changes) == (r["pairs"], r["correct"], r["switches"]),
                "semantic contrasts",
            )
            byans = [
                sum(
                    int(pairs[k][t][m + "_choice"]) == u and correct(k, t)
                    for k in ids
                    for t in (0, 1)
                )
                for u in (0, 1)
            ]
            need(byans == r["by_option"], "position")
    total = report["counts"]

    def col(name):
        return np.array(
            [[int(pairs[k][t][name]) for t in (0, 1)] for k in ids], np.int64
        )

    for k in (
        "compact_prompt",
        "compact_output",
        "full_prompt",
        "full_output",
        "usable",
        "parsed",
        "equivalent",
    ):
        need(int(col(k).sum()) == total[k], "request total")
    a, b = col("compact_prompt") + 1, col("full_prompt") + col("full_output")
    need(
        a.sum() == total["compact"]
        and b.sum() == total["full"]
        and int((a < b).sum()) == total["fewer"]
        and abs(100 * (1 - a.sum() / b.sum()) - total["saving"]) < 1e-9,
        "token ratio",
    )
    names = ["beyond_blind", "full_program", "sft", "base"]
    x = hits["fresh"].astype(float)
    diffs = (
        np.stack(
            [x - 0.5, x - hits["program"], x - hits["sft"], x - hits["base"]], axis=3
        )
        * 100
    )
    d = diffs.mean((1, 2))
    rng = np.random.default_rng(147)
    strata = np.array([group[g] for g in sorted(group)])
    values = []
    ratios = []
    for _ in range(200):
        ids = rng.integers(0, 24, (50, 24, 24))
        q = np.take_along_axis(strata[None], ids, axis=2).reshape(50, -1)
        values.append(d[q].mean(1))
        ratios.extend(100 * (1 - a[q].sum((1, 2)) / b[q].sum((1, 2))))
    ci = np.percentile(np.vstack(values), [2.5, 97.5], axis=0)
    need(
        np.allclose(np.percentile(ratios, [2.5, 97.5]), total["ci"], atol=1e-9, rtol=0),
        "token interval",
    )
    ext = np.ones(4)
    for _ in range(200):
        sign = rng.integers(0, 2, (50, 576)) * 2 - 1
        ext += (abs(sign @ d) >= abs(d.sum(0)) - 1e-11).sum(0)
    p = ext / 10001
    order = np.argsort(p)
    correct = np.zeros(4)
    correct[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(4, 0, -1))
    )
    for j, name in enumerate(names):
        tab = report["tests"][name]
        tests = dict(
            p=p[j],
            holm=correct[j],
            delta=d[:, j].mean(),
            ci=ci[:, j],
            trials=x.size,
            wins=(diffs[:, :, :, j] > 0).sum(),
            losses=(diffs[:, :, :, j] < 0).sum(),
            graphs_won=(d[:, j] > 0).sum(),
            graphs_lost=(d[:, j] < 0).sum(),
        )
        need(
            all(np.allclose(tab[k], v, atol=1e-9, rtol=0) for k, v in tests.items()),
            "graph comparison " + name,
        )


def audit(templates, paired):
    with ZipFile(templates) as roots, ZipFile(paired) as z:
        integrity(roots)
        integrity(z)
        graphs = {}
        for r in rows(roots, "graphs"):
            (data,) = (
                json.loads(v) for v in r["question"].splitlines() if v.startswith("{")
            )
            graphs[r["graph"]] = dict(
                n=int(r["n"]),
                edges=data["undirected edges"],
                opt=set(json.loads(r["masks"])),
                optimum=int(r["optimum"]),
                cell=(int(r["n"]), int(r["density"]), int(r["wording"])),
            )
        pairs = questions(z, graphs)
        hits = validate(roots, z, graphs, pairs)
        rep = json.loads(z.read("summary.json"))
        need((rep["n"], rep["requests"], rep["trials"]) == (576, 1152, 18432), "counts")
        statistics(graphs, pairs, hits, rep)
        print(
            "VERIFIED",
            len(graphs),
            len(pairs) * 2,
            hits["known"].size,
            len(hits),
            len(rep["tests"]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("templates")
    p.add_argument("paired")
    audit(**vars(p.parse_args()))
