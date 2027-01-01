"""Recompute rule meanings, original cut scores and grouped inference from two releases."""

import argparse
from collections import Counter, defaultdict
import json
import math
import re
from zipfile import ZipFile
import numpy as np

from experiments.meaning_factor_v1.audit import (
    interpret,
    integrity,
    objective,
    optimum,
    rows,
    need,
    TOKENS,
    SEEDS,
)
from qihc.experiment_runtime.paired_audit import check_equal, recalculate

TAGS = ("qwen4", "llama", "base", "fresh")
REQUESTS = {
    "factor2": ("P1", "Q1"),
    "factor4": ("P0", "Q0", "P1", "Q1"),
    "direct2": ("d11", "d10"),
    "direct4": ("d11", "d00", "d10", "d01"),
}
MODES = set(REQUESTS["factor4"] + REQUESTS["direct4"])
# Under these conditions, the first written setting is the one for the
# second state. This table is independent of the generator's formatting keys.
REVERSED = {(1, "P"), (5, "Q"), (8, "P"), (15, "P"), (16, "P"), (17, "Q"), (20, "Q")}


def parse_rules(lines, f):
    mapping = {}
    first = {}
    skeleton = []
    for line in lines:
        group = re.search(r"\b([PQ])\b", line)[1]
        names = re.findall(TOKENS, line)
        settings = re.findall(
            r"\b(one|zero)\b", line.replace("The one labeled", "The setting labeled")
        )
        need(
            len(names) == len(set(names)) == 2 and settings and group not in mapping,
            "two names",
        )
        bit = (settings[0] == "one") ^ ((f, group) in REVERSED)
        mapping[group] = names[int(not bit)]
        first[group] = int(bit)
        skeleton.append(re.sub(r"\b(one|zero)\b", "X", re.sub(TOKENS, "Z", line)))
    need(set(mapping) == {"P", "Q"}, "roles")
    return (
        int(mapping["P"] != mapping["Q"]),
        (bool(re.search(r"\bQ\b", lines[0])), first["P"], first["Q"]),
        tuple(sorted(skeleton)),
    )


def predict(r, arm):
    if arm == "direct2":
        return int(r["d11"] - r["d10"] > 0)
    if arm == "direct4":
        return int((r["d11"] + r["d00"]) > (r["d10"] + r["d01"]))
    a, b = r["P1"], r["Q1"]
    if arm == "factor4":
        a -= r["P0"]
        b -= r["Q0"]
    return int(a > 0) ^ int(b > 0)


def reference(z):
    integrity(z)
    gs = json.loads(z.read("graphs.json"))
    refs = {k: optimum(g["n"], g["edges"])[0] for k, g in gs.items()}
    qs = {r["request"]: r for r in rows(z, "requests")}
    truth = {}
    for key, r in qs.items():
        name = r["graph"]
        h, t, _, labels, edges = interpret(r["question"])
        need(
            (int(r["group"]), int(r["opposite"])) == (h, t)
            and edges == gs[name]["edges"]
            and int(r["optimum"]) == refs[name],
            "unabridged request",
        )
        truth[key] = (h, t, labels, edges)
    display = {}
    for r in rows(z, "decisions"):
        k = r["request"]
        h, t, _, edges = truth[k]
        y = int(r["known_mask"]) ^ (h if t else 0)
        name = qs[k]["graph"]
        s = int(r["seed"])
        need(
            s in SEEDS
            and display.setdefault((name, s), y) == y
            and int(r["known_score"]) == objective(y, edges),
            "same sample",
        )
    need(len(display) == 576 * 16 and len(qs) == 1152, "sample count")
    # A check on all statistics uses only the original cut objective,
    # independently maximized by max-plus elimination.
    values = {}
    for k, (h, t, _, edges) in truth.items():
        name = qs[k]["graph"]
        for pred in (0, 1):
            values[k, pred] = [
                int(
                    objective(display[name, s] ^ (h if t != pred else 0), edges)
                    == refs[name]
                )
                for s in SEEDS
            ]
    suffix = {}
    for r in rows(z, "queries"):
        if r["query"] in MODES:
            k = r["request"]
            suffix[k, r["query"]] = r["content"].splitlines()[-1]
    costs = {
        method: sum(
            int(r[method + "_prompt"]) + int(r[method + "_output"]) for r in qs.values()
        )
        for method in ("full", *REQUESTS)
    }
    return qs, truth, values, suffix, costs


def read_queries(z, qs, truth, suffix):
    data = defaultdict(dict)
    texts = {}
    bags = {}
    for r in rows(z, "queries"):
        k, mode = r["id"], r["mode"]
        arm, key = k.split("-", 1)
        lines = r["prompt"].splitlines()
        labels = ["same", "different"] if mode.startswith("d") else truth[key][2]
        need(
            [r["left"], r["right"]] == labels
            and len(lines) == 3
            and lines[-1] == suffix[key, mode]
            and mode not in data[k]
            and texts.setdefault(k, lines[:2]) == lines[:2],
            "prompt and labels",
        )
        base = (arm, qs[key]["graph"], mode)
        need(
            bags.setdefault(base, Counter(r["prompt"])) == Counter(r["prompt"]),
            "counterfactual",
        )
        data[k][mode] = {}
        for tag in TAGS:
            x, y = float(r[tag + "_left"]), float(r[tag + "_right"])
            n = int(r[tag + "_tokens"])
            need(math.isfinite(x - y) and n > 0, "logits")
            data[k][mode][tag] = y - x, n
    need(
        len(data) == 2304 and all(set(v) == MODES for v in data.values()),
        "logits coverage",
    )
    return data, texts


def check_design(texts, labels, truth, qs):
    freq = Counter()
    style_key = {}
    cells = defaultdict(set)
    for idx, lines in texts.items():
        arm, key = idx.split("-", 1)
        f = labels[idx]
        r = qs[key]
        if arm == "given":
            need(
                lines == r["question"].splitlines()[3:5] and f == int(r["wording"]),
                "given",
            )
            continue
        need(arm == "new" and 0 <= f < 24, "new clauses")
        t, pos, spec = parse_rules(lines, f)
        need(
            t == truth[key][1] and style_key.setdefault(f, spec) == spec,
            "changed meaning",
        )
        freq[f, pos] += 1
        cells[f].add((r["n"], r["density"], r["wording"]))
    need(
        len(style_key) == len(set(style_key.values())) == 24
        and len(freq) == 192
        and set(freq.values()) == {6}
        and all(len(v) == 24 for v in cells.values()),
        "balance",
    )


def check_decisions(z, qs, truth, data, values):
    results = defaultdict(dict)
    meta = defaultdict(Counter)
    labels = {}
    for r in rows(z, "decisions"):
        idx, k, method, tag = r["id"], r["source"], r["method"], r["tag"]
        arm, f = r["arm"], int(r["style"])
        logits = {q: v[tag][0] for q, v in data[idx].items()}
        n = sum(data[idx][q][tag][1] for q in REQUESTS[method])
        m = len(REQUESTS[method])
        pred = predict(logits, method)
        t = truth[k][1]
        need(
            labels.setdefault(idx, f) == f
            and idx == arm + "-" + k
            and r["graph"] == qs[k]["graph"]
            and (int(r["input"]), int(r["output"])) == (n, m)
            and int(r["truth"]) == t
            and int(r["pred"]) == pred,
            "readout",
        )
        bits = values[k, pred]
        need("".join(map(str, bits)) == r["hit_bits"], "returned switches")
        name = ".".join([arm, tag, method])
        need((f, k) not in results[name], "duplicate")
        results[name][f, k] = bits
        meta[name].update(
            dict(
                questions=1,
                correct=int(pred == t),
                hits=sum(bits),
                trials=16,
                prompt=n,
                output=m,
            )
        )
    need(
        len(results) == 32 and all(len(v) == 1152 for v in results.values()),
        "decisions",
    )
    totals, styles = {}, {}
    for name, x in meta.items():
        totals[name] = dict(
            x,
            hit_rate=100 * x["hits"] / x["trials"],
            tokens=(x["prompt"] + x["output"]) / 1152,
        )
        if name.startswith("new."):
            styles[name[4:]] = [
                sum(sum(bits) for (i, k), bits in results[name].items() if i == f)
                for f in range(24)
            ]
    return results, totals, styles, labels


def compare(results):
    def a(tag, method):
        r = results["new." + tag + "." + method]
        return np.array([r[k] for k in sorted(r)]).reshape(24, 768) * 100.0

    diff = {tag: a(tag, "factor4") - a(tag, "direct4") for tag in TAGS}
    diff["two"] = a("fresh", "factor4") - a("fresh", "factor2")
    diff["half"] = a("fresh", "factor4") - 50
    return recalculate(diff, {(0,): list(range(24))}, 157)


def audit(factor, words):
    with ZipFile(factor) as z:
        qs, truth, values, suffix, costs = reference(z)
    with ZipFile(words) as z:
        integrity(z)
        data, texts = read_queries(z, qs, truth, suffix)
        results, totals, styles, labels = check_decisions(z, qs, truth, data, values)
        check_design(texts, labels, truth, qs)
        tests = compare(results)
        saved = {}
        for method in ("factor2", "factor4"):
            v = totals["given.fresh." + method]
            saved[method] = {
                k: 100.0 * (1 - (v["prompt"] + v["output"]) / costs[k])
                for k in ("full", method)
            }
        actual = dict(
            known=sum(sum(values[k, u[1]]) for k, u in truth.items()),
            reversed=sum(sum(values[k, 1 - u[1]]) for k, u in truth.items()),
            totals=totals,
            by_style=styles,
            full_cost=costs,
            saved=saved,
            tests=tests,
        )
        check_equal(actual, json.loads(z.read("summary.json")), "release")
    print(
        "VERIFIED",
        len(qs),
        len(data),
        sum(len(v) * 16 for v in results.values()),
        len(tests),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("factor")
    p.add_argument("words")
    args = p.parse_args()
    audit(args.factor, args.words)
