"""Rescore every constrained vector and match each cap to the independent tokenizer ledger."""

from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import argparse
import hashlib
import json
import numpy as np

from experiments.meaning_factor_v1.audit import (
    objective,
    interpret,
    integrity,
    rows,
    need,
    SEEDS,
)
from qihc.experiment_runtime.paired_audit import check_equal, recalculate

MATCH = {
    "immediate": "factor2",
    "reason": "factor4",
    "base_immediate": "base_factor2",
    "base_reason": "base_factor4",
}


def check_trial(r, req, graph, optimal, old):
    arm = r["method"]
    n = graph["n"]
    k = req["request"]
    h, t, _, _, edges = interpret(req["question"])
    a = int(r["mask"])
    need(
        edges == graph["edges"]
        and int(r["opposite"]) == t
        and req["graph"] == r["graph"]
        and k == r["request"],
        "join",
    )
    need(
        0 <= a < 1 << n and int(r["n"]) == n and len(edges) == int(r["m"]),
        "answer dimension",
    )
    x = a ^ (h if t else 0)
    cut = objective(x, edges)
    need(
        int(r["optimum"]) == int(req["optimum"])
        and cut == int(r["cut"]) <= int(r["optimum"])
        and int(r["hit"]) == (x in optimal) == (cut == int(r["optimum"])),
        "direct score",
    )
    reasoning = arm.endswith("reason")
    prefix = int(r["prefix"])
    need(prefix >= 2 if reasoning else prefix == 0, "direct prefix")
    slots = prefix + 2 * n + (3 if reasoning else 1)
    limit = int(req["factor4_prompt"]) + int(req["factor4_output"])
    total = int(r["prompt"]) + slots
    need(
        limit == int(r["ceiling"])
        and slots == int(r["output"])
        and slots < total <= limit
        and (total == limit) == int(r["at_limit"]),
        "token cap",
    )
    tag = MATCH[arm]
    view = tag.removeprefix("base_")
    need(
        int(r["solver_tokens"])
        == int(req[view + "_prompt"]) + int(req[view + "_output"])
        and tag == r["solver"],
        "paired method",
    )
    hits = score = 0
    for s in SEEDS:
        u = int(old[k, s][tag + "_mask"]) ^ (h if t else 0)
        v = objective(u, edges)
        need(
            v == int(old[k, s][tag + "_score"])
            and (u in optimal) == int(old[k, s][tag + "_hit"]),
            "paired score",
        )
        score += v
        hits += int(u in optimal)
    need(
        hits == int(r["solver_hits"]) and score == int(r["solver_edges"]),
        "solver totals",
    )


def verify(records, graphs, stats):
    labels = sorted(graphs)
    cells = defaultdict(list)
    for i, g in enumerate(labels):
        d = graphs[g]
        cells[d["n"], d["density"], d["wording"]].append(i)
    need(len(cells) == 24 and {len(c) for c in cells.values()} == {24}, "strata")
    totals = {}
    delta = {}
    for a in MATCH:
        values = [records[a, g, t] for g in labels for t in (0, 1)]

        def vec(k):
            return np.array([int(x[k]) for x in values], np.int64)

        made = vec("hit")
        hs = vec("solver_hits")
        usage = vec("prompt") + vec("output")
        cost = vec("solver_tokens")
        delta[a] = (hs - 16 * made).reshape(-1, 2) * 6.25
        totals[a] = dict(
            hits=made.sum(),
            both=(made[0::2] * made[1::2]).sum(),
            percent=made.sum() * 100 / len(made),
            edges=(vec("cut") / vec("m")).mean() * 100,
            solver_hits=hs.sum(),
            solver_percent=hs.sum() * 100 / (len(hs) * 16),
            solver_edges=(vec("solver_edges") / vec("m")).mean() * 6.25,
            prompt=vec("prompt").sum(),
            output=vec("output").sum(),
            tokens=usage.sum(),
            mean=usage.mean(),
            at_limit=vec("at_limit").sum(),
            budget=vec("ceiling").sum(),
            solver_tokens=cost.sum(),
            solver_mean=cost.mean(),
            solver_saving=100 * (usage.sum() - cost.sum()) / usage.sum(),
            by_meaning=[made[t::2].sum() for t in (0, 1)],
            by_size=[made[vec("n") == n].sum() for n in (15, 21, 27)],
        )
    check_equal(
        dict(
            graphs=len(graphs),
            requests=len(graphs) * 2,
            valid_responses=len(records),
            totals=totals,
            tests=recalculate(delta, cells, 154),
        ),
        stats,
        "direct",
    )


def audit(a, b):
    with ZipFile(a) as source, ZipFile(b) as z:
        integrity(z)
        integrity(source)
        report = json.loads(z.read("summary.json"))
        with a.open("rb") as original:
            need(
                report.pop("factor")
                == hashlib.file_digest(original, "sha256").hexdigest(),
                "input archive",
            )
        graphs = json.loads(source.read("graphs.json"))
        opt = {g: set(v) for g, v in json.loads(source.read("optima.json")).items()}
        requests = {v["request"]: v for v in rows(source, "requests")}
        prev = {(r["request"], int(r["seed"])): r for r in rows(source, "decisions")}
        prompts = {}
        for x in rows(z, "prompts"):
            k = x["request"]
            original = requests[k]
            need(
                k not in prompts
                and x["graph"] == original["graph"]
                and all(
                    x[m].startswith(original["question"] + "\n")
                    for m in ("immediate", "reason")
                ),
                "request identity",
            )
            prompts[k] = x
        need(
            len(graphs) == 576
            and set(prompts) == set(requests)
            and len(requests) == 1152
            and len(prev) == 18432,
            "coverage",
        )
        table = {}
        for r in rows(z, "answers"):
            g, k = r["graph"], r["request"]
            i = r["method"], g, int(r["opposite"])
            need(i not in table and i[0] in MATCH, "trial ID")
            check_trial(r, requests[k], graphs[g], opt[g], prev)
            table[i] = r
        need(len(table) == 4608, "direct runs")
        verify(table, graphs, report)
        print("VERIFIED", len(graphs), len(table), 16 * len(table), 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("factor", type=Path)
    p.add_argument("direct", type=Path)
    a = p.parse_args()
    audit(a.factor, a.direct)
