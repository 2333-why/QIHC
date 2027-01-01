"""Follow the same graph across writers, from the signs to the returned bits."""

from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
import argparse
import json

import numpy as np

from . import audit as a
from .design import sealed

CHECKS = (*a.KEYS[2:], "draws2", "draws3")


def label(edges, objective):
    if not objective:
        return "invalid"
    weights = objective["quadratic"]
    sign = 1 if objective["sense"] == "min" else -1
    if sorted([i, j] for i, j, _ in weights) != edges:
        return "other_support"
    values = {sign * v for _, _, v in weights}
    if len(values) != 1:
        return "nonuniform"
    value = values.pop()
    if value < 0:
        return "reversed"
    a.need(value == 2, "unit cut coefficient in this panel")
    return "correct"


def analyze(z, words):
    a.integrity(z)
    a.need(
        json.loads(z.read("parents.json")) == {"pbit_words.zip": a.sha(words)},
        "parents",
    )
    with ZipFile(words) as w:
        choice = a.instructions(w)[0]["factor4"]
    gs = json.loads(z.read("settings.json"))
    proof = json.loads(z.read("optima.json"))
    a.certify(gs, proof)
    matrices, totals = a.records(z, gs, proof)
    summary = json.loads(z.read("summary.json"))
    what = {}
    counts = {t: Counter() for t in a.TAGS}
    empty = Counter()
    for r in a.read(z, "programs"):
        g, t = r["graph"], r["writer"]
        f = json.loads(r["program"])
        obj = f["objective"] if int(r["usable"]) else None
        mode = label(gs[g]["edges"], obj)
        what[g, t] = mode
        counts[t][mode] += 1
        a.need(int(r["interactions"]) == (mode == "correct"), "coefficient")
        if obj and not obj["quadratic"]:
            a.need(r["kind"] == "none", "empty program correction")
            empty[t] += 1
    matched = Counter()
    masks = defaultdict(dict)
    for r in a.read(z, "answers"):
        k = (r["graph"], int(r["seed"]))
        masks[k][r["writer"]] = tuple(r[field] for field in CHECKS)
    for (g, _), rows in masks.items():
        for t in ("sft", "fresh"):
            if what[g, t] == "correct":
                a.need(rows[t] == rows["compiler"], "compiled trajectory")
                matched[t] += 1
    by_start, change = defaultdict(Counter), defaultdict(Counter)
    ones = choice.sum(axis=1)
    per = {}
    for t in a.TAGS:
        a.need(counts[t]["correct"] == totals[t]["interactions"], "writer counts")
        score = sum(
            (576 - ones[j]) * matrices[t]["early0"][:, :, j].astype(np.int64)
            + ones[j] * matrices[t]["early1"][:, :, j].astype(np.int64)
            for j in range(2)
        )
        a.need(
            score.sum() == summary["totals"]["full" if t == "fresh" else t], "all hits"
        )
        per[t] = score.sum(axis=1)
    for j, g in enumerate(sorted(gs)):
        x, y = (what[g, t] for t in ("sft", "fresh"))
        move = f"{int(x=='correct')}{int(y=='correct')}"
        for part in (by_start[x], change[move]):
            part["graphs"] += 1
            part["now_correct"] += int(y == "correct")
            for t in a.TAGS:
                part[t] += int(per[t][j])
            part["gain"] += int(per["fresh"][j] - per["sft"][j])
    for table in (change, by_start):
        a.need(
            sum(c["gain"] for c in table.values())
            == summary["totals"]["full"] - summary["totals"]["sft"],
            "conservation",
        )
    return dict(
        categories=counts,
        transitions=change,
        previous=by_start,
        without_pairs=empty,
        identical=matched,
        compared=list(CHECKS),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for field in ("words", "archive", "dest"):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    with ZipFile(args.archive) as z:
        stats = analyze(z, args.words)
    value = dict(source=a.sha(args.archive), words=a.sha(args.words), results=stats)
    print("CHECKED", dict(stats["identical"]), sealed(args.dest, value))
