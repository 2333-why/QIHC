"""Score fixed numerical solutions without generating any new search samples."""

from collections import defaultdict
import csv
import gzip
from io import TextIOWrapper
import json
import math
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from experiments.chain_scale_v1.report import paired
from experiments.meaning_factor_v1.report import COSTS, table
from . import design as d, decode as gpu
from .design import (
    ARMS,
    TAGS,
    TESTS,
    OUTS,
    ROOT,
    N,
    QUERY,
    load,
    need,
    digest,
    value_digest,
    sealed,
)

PANEL = "9692cf7bbaf30bd1278c45eefda12d9706cd594710b7b910cf3afe888f059a8d"
PARENT = "45adf28b00917a338f13fb96505378e51bd3750285e88e34d71914d25a75be51"
NUMERIC = d.old.ROOT / "pbit_factor.zip"
TARGET = ROOT / "tables"
REPORT = ROOT / "report.json"
OUTPUT = ROOT / "pbit_words.zip"
SEEDS = tuple(d.old.SEEDS)


def responses(meta, cs):
    record = load(gpu.SOURCES)
    need(
        digest(d.LOCK) == PANEL == record["panel"]
        and record["payload"] == digest(gpu.RAW),
        "locked responses",
    )
    raw = json.loads(gzip.decompress(gpu.RAW.read_bytes()))
    need(set(record["ready"]) == set(raw) == set(TAGS), "checkpoints")
    for lane, tags in d.LANES.items():
        cfg = gpu.protocol(lane)
        m = meta["models"][str(lane)]
        for tag in tags:
            rs = raw[tag]
            check = record["ready"][tag]
            body = dict(protocol=cfg, tag=tag, table=rs, digest=value_digest(rs))
            need(
                cfg == check["protocol"]
                and value_digest(body) == check["digest"]
                and set(rs) == {c["id"] for c in cs},
                "source",
            )
            lookup = {}
            distinct = {}
            for k, row in rs.items():
                need(set(row) == set(QUERY), "queries")
                lookup[k] = {}
                for mode, r in row.items():
                    h = r["input"]
                    need(
                        distinct.setdefault(h, r) == r
                        and 0 < r["tokens"] <= m["max_tokens"]
                        and len(r["logits"]) == 2
                        and all(math.isfinite(v) for v in r["logits"]),
                        "answers",
                    )
                    lookup[k][mode] = h
            need(
                len(distinct) == m["distinct"] and value_digest(lookup) == m["lookup"],
                "request keys",
            )
    return raw


def source():
    need(digest(NUMERIC) == PARENT, "numerical archive")
    with ZipFile(NUMERIC) as z:
        graphs = json.loads(z.read("graphs.json"))
        opt = {name: set(v) for name, v in json.loads(z.read("optima.json")).items()}
        with TextIOWrapper(z.open("requests.csv"), encoding="utf8") as f:
            requests = {r["request"]: r for r in csv.DictReader(f)}
        masks = {}
        trials = defaultdict(dict)
        with TextIOWrapper(z.open("decisions.csv"), encoding="utf8") as f:
            for row in csv.DictReader(f):
                key = row["request"]
                req = requests[key]
                g = req["graph"]
                seed = int(row["seed"])
                t = int(req["opposite"])
                h = int(req["group"])
                y = int(row["known_mask"]) ^ (h * t)
                need(
                    masks.setdefault((g, seed), y) == y
                    and row["graph"] == g
                    and int(row["opposite"]) == t
                    and 0 <= y < 1 << graphs[g]["n"]
                    and seed not in trials[key],
                    "display samples",
                )
                values = [int((y ^ (h * (t ^ v))) in opt[g]) for v in (0, 1)]
                need(
                    sum(values) <= 1 and values[t] == int(row["known_hit"]),
                    "correct assignment",
                )
                trials[key][seed] = values
    need(
        len(requests) == 2 * N
        and len(masks) == N * len(SEEDS)
        and set(trials) == set(requests)
        and all(tuple(sorted(z)) == SEEDS for z in trials.values()),
        "coverage",
    )
    return requests, {
        k: np.asarray([r[v] for v in SEEDS], int).T for k, r in trials.items()
    }


def decisions(row):
    # Same question decoder as the original panel. The exercise drops choice.
    logits = {mode: r["logits"] for mode, r in row.items()}
    logits["choice"] = (0, 0)
    result = d.old.infer({"order": 0}, logits)
    del result["pair"]
    return result


def budget(row, method):
    keys = COSTS[method]
    return sum(row[k]["tokens"] for k in keys), len(keys)


def evaluate(cs, answers, requests, vectors):
    questions = []
    choices = []
    for c in cs:
        idx = c["id"]
        ref = c["source"]
        req = requests[ref]
        t = int(req["opposite"])
        need(
            req["graph"] == c["graph"] and len(c["question"].splitlines()) == 2, "graph"
        )
        for mode in QUERY:
            question, labels = d.old.query(c, mode)
            row = dict(
                id=idx, mode=mode, prompt=question, left=labels[0], right=labels[1]
            )
            for tag in TAGS:
                v = answers[tag][idx][mode]
                row[tag + "_tokens"] = v["tokens"]
                row[tag + "_left"], row[tag + "_right"] = v["logits"]
            questions.append(row)
        for tag in TAGS:
            data = answers[tag][idx]
            pred = decisions(data)
            for method in OUTS:
                bit = pred[method]
                prompt, output = budget(data, method)
                hits = "".join(map(str, vectors[ref][bit]))
                choices.append(
                    dict(
                        id=idx,
                        source=ref,
                        graph=c["graph"],
                        arm=c["arm"],
                        style=c["style"],
                        tag=tag,
                        method=method,
                        truth=t,
                        pred=bit,
                        input=prompt,
                        output=output,
                        hit_bits=hits,
                    )
                )
    return questions, choices


def totals(rows):
    n = len(rows)
    hits = sum(r["hit_bits"].count("1") for r in rows)
    return dict(
        questions=n,
        correct=sum(r["truth"] == r["pred"] for r in rows),
        hits=hits,
        trials=n * len(SEEDS),
        hit_rate=100 * hits / (n * len(SEEDS)),
        prompt=sum(r["input"] for r in rows),
        output=sum(r["output"] for r in rows),
        tokens=sum(r["input"] + r["output"] for r in rows) / n,
    )


def contrasts(groups):
    def array(tag, method):
        rows = sorted(groups["new", tag, method], key=lambda r: (r["style"], r["id"]))
        need(
            len(rows) == 2 * N
            and all(r["style"] == j // 48 for j, r in enumerate(rows)),
            "within style",
        )
        return np.array([list(map(int, r["hit_bits"])) for r in rows], float).reshape(
            24, -1
        )

    delta = [array(tag, "factor4") - array(tag, "direct4") for tag in TAGS]
    continued = array("fresh", "factor4")
    delta.extend([continued - array("fresh", "factor2"), continued - 0.5])
    return paired([0] * 24, [100 * v for v in delta], names=TESTS, seed=157)


def summarize(choices, req, vec):
    groups = defaultdict(list)
    for row in choices:
        groups[(row["arm"], row["tag"], row["method"])].append(row)
    need(
        len(groups) == len(ARMS) * len(TAGS) * len(OUTS)
        and all(len(v) == 2 * N for v in groups.values()),
        "coverage",
    )
    tests = contrasts(groups)
    costs = {
        k: sum(int(v[k + "_prompt"]) + int(v[k + "_output"]) for v in req.values())
        for k in ("full", *OUTS)
    }
    known = sum(int(vec[k][int(r["opposite"])].sum()) for k, r in req.items())
    reverse = sum(int(vec[k][1 - int(r["opposite"])].sum()) for k, r in req.items())
    totals_by = {".".join(k): totals(rows) for k, rows in groups.items()}
    styles = {}
    for tag in TAGS:
        for method in OUTS:
            rows = groups["new", tag, method]
            styles[tag + "." + method] = [
                totals([r for r in rows if r["style"] == f])["hits"] for f in range(24)
            ]
    savings = {
        m: {
            k: 100
            * (
                1
                - sum(r["input"] + r["output"] for r in groups["given", "fresh", m])
                / costs[k]
            )
            for k in ("full", m)
        }
        for m in ("factor2", "factor4")
    }
    return dict(
        known=known,
        reversed=reverse,
        totals=totals_by,
        by_style=styles,
        full_cost=costs,
        saved=savings,
        tests=tests,
    )


NOTE = """# Interpreting two rules without resending the graph

Use pbit_factor.zip for the original graphs, conditions, exact optima and frozen
display solutions. Source identifies its request. Given copies the two display
rules. New uses a prewritten pair selected by style, numbered from 0.
In both panels a model sees one question at a time. All four methods charge
the full prompt at each call plus one selected token. No saving is credited for
caching repeated input sequences. Llama and Qwen use different vocabularies.

Queries.csv supplies prompts, labels, lengths and four pairs of next-token
logits per query. Use right minus left. Direct2 predicts one if d11 exceeds
d10. Direct4 compares d11 plus d00 with d10 plus d01. Factor2 takes the XOR
of the positive signs for P1 and Q1. Factor4 uses the same XOR for P1-P0
and Q1-Q0. For each decision recover the display mask by flipping the group
in known_mask when opposite is one. For pred one, flip the group in that
display mask to get the returned switches. Evaluate using the true condition.
The digits in hit_bits are the 16 exact optimum hits in increasing seed order.

The four checkpoint keys denote factor4 minus direct4 within that model.
Two and half compare continued factor4 to factor2 and 50 percent. The
primary units for all six tests are the 24 pairs of new templates, each with
48 requests. Fields graphs_won and graphs_lost count template pairs.
Confidence intervals use 10000 resamples. Paired sign flips, seed 157,
and Holm adjustment apply to the six tests. Differences are percentage points.
"""


def score():
    meta, cs = d.inputs()
    answers = responses(meta, cs)
    requests, vectors = source()
    questions, choices = evaluate(cs, answers, requests, vectors)
    stats = summarize(choices, requests, vectors)
    TARGET.mkdir(exist_ok=True)
    table(TARGET / "queries.csv", questions)
    table(TARGET / "decisions.csv", choices)
    (TARGET / "README.md").write_text(NOTE, encoding="utf-8", newline="\n")
    sealed(TARGET / "summary.json", stats)
    names = ("queries.csv", "decisions.csv", "summary.json", "README.md")
    checks = {name: digest(TARGET / name) for name in names}
    result = dict(
        panel=PANEL,
        source=digest(gpu.SOURCES),
        parent=PARENT,
        checks=checks,
        analysis=digest(Path(__file__)),
        results=stats,
    )
    print("REPORT", sealed(REPORT, result))
    part = OUTPUT.with_suffix(".part")
    lines = "".join(k + "  " + n + "\n" for n, k in checks.items())
    with ZipFile(part, "w", ZIP_DEFLATED) as z:
        for name in (*names, "SHA256SUMS"):
            data = (
                lines.encode() if name == "SHA256SUMS" else (TARGET / name).read_bytes()
            )
            z.writestr(
                ZipInfo(name, date_time=(2027, 1, 2, 0, 0, 0)),
                data,
                compress_type=ZIP_DEFLATED,
            )
    if OUTPUT.exists():
        need(digest(OUTPUT) == digest(part), "preserve archive")
        part.unlink()
    else:
        part.replace(OUTPUT)
    print("ARCHIVE", digest(OUTPUT), OUTPUT.stat().st_size)


if __name__ == "__main__":
    score()
