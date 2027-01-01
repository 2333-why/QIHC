"""Unblind once, then test six contrasts on the independent set of templates."""

from collections import Counter
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from experiments.chain_scale_v1.report import cell_list, paired
from experiments.meaning_pair_v1.report import check_program, table
from experiments.paper_evidence_v1.questions import solve
from . import design as d, study as s
from .study import (
    REPORT,
    ROOT,
    N,
    SEEDS,
    QUERY,
    TAGS,
    METHODS,
    TRUTH,
    OUTS,
    need,
    digest,
    load,
    sealed,
    value_digest,
)

TARGET = ROOT / "tables"
OUTPUT = ROOT / "pbit_factor.zip"
COSTS = dict(
    pair=("choice",),
    direct2=("d11", "d10"),
    direct4=("d11", "d10", "d01", "d00"),
    factor2=("P1", "Q1"),
    factor4=("P1", "Q1", "P0", "Q0"),
)


def references(graphs):
    r = load(d.REF)
    need(digest(d.REF) == s.REFERENCE and r["panel"] == s.PANEL, "reference binding")
    paths = [ROOT / (key + ".json") for key in ("references", "optima")]
    for f in paths:
        need(digest(f) == r[f.stem], "reference file")
    refs, answers = map(load, paths)
    need(len(answers) == len(refs) == len(graphs) == N, "reference coverage")
    for name, g in sorted(graphs.items()):
        k = "n" + name
        masks = answers[k]
        need(
            sorted(solve("MAXCUT", g["n"], {"undirected edges": g["edges"]})) == masks
            and masks,
            "all optima",
        )
        need(
            all(d.prev.cut(y, g["edges"]) == refs[k]["optimum"] for y in masks),
            "values",
        )
    return {name: answers["n" + name] for name in graphs}


def start():
    frozen = load(s.FROZEN)
    need(
        frozen["version"] == s.version()
        and frozen["physical"] == digest(s.PHYSICAL)
        and frozen["sources"] == digest(s.gpu.SOURCES)
        and len(frozen["records"]) == N,
        "freeze",
    )
    _, gs, _ = d.inputs()
    for name in gs:
        need(frozen["records"][name] == digest(s.path(name)), "decisions changed")
    return gs


def grade(graphs, answers):
    requests, decisions, questions = [], [], []
    for i, (name, pair, preds, display, cfg) in enumerate(s.batches()):
        saved = s.core.f.read(s.path(name), cfg)
        g = graphs[name]
        opt = set(answers[name])
        optimum = d.prev.cut(next(iter(opt)), g["edges"])
        h = s.group_mask(pair[0])
        need(s.group_mask(pair[1]) == h and d.prev.cut(h, g["edges"]) % 2, "boundary")
        need(not any((v ^ h) in opt for v in opt), "shared solution")
        for c in pair:
            k = c["id"]
            t = int(k == d.prev.label(name, 1))
            pred = preds[k]
            r = saved[k]
            guesses = s.infer(c, pred)
            hrow = pred["program"]
            model = hrow["value"]["model"]
            a, b, why = s.core.study.contract(c, model)
            need(
                r["usable"] == int(a is not None)
                and r["kind"] == why
                and r["parsed"] == int(model is not None),
                "program",
            )
            equal = int(check_program(g, h, t, b))
            row = dict(
                graph=name,
                request=k,
                shard=c["shard"],
                opposite=t,
                order=c["order"],
                group=h,
                n=g["n"],
                density=g["density"],
                wording=g["wording"],
                question=c["question"],
                optimum=optimum,
                general=d.panel.preflight.prompt(c),
                full_prompt=hrow["prompt_tokens"],
                full_output=hrow["completion_tokens"],
                draft=hrow["value"]["raw"],
                program=json.dumps(model, separators=(",", ":")),
                feedback=why,
                parsed=r["parsed"],
                usable=r["usable"],
                equivalent=equal,
            )
            for q in QUERY:
                text, labels = d.query(c, q)
                u = dict(
                    request=k,
                    query=q,
                    content=text,
                    left=labels[0],
                    right=labels[1],
                    prompt=pred["fresh"][q]["tokens"],
                    output=1,
                )
                for tag in TAGS:
                    u[tag + "_left"], u[tag + "_right"] = pred[tag][q]["logits"]
                questions.append(u)
            for method, queries in COSTS.items():
                row[method + "_prompt"] = sum(
                    pred["fresh"][q]["tokens"] for q in queries
                )
                row[method + "_output"] = len(queries)
            row.update({tag + "_bit": a for tag, a in guesses.items()})
            requests.append(row)
            for j, z in enumerate(SEEDS):
                v = dict(graph=name, request=k, seed=z, opposite=t, optimal=optimum)
                for method in (*METHODS, TRUTH):
                    y = display[j]
                    mask = (
                        y ^ (h if t else 0)
                        if method == TRUTH
                        else r["answers"][method][j]
                    )
                    if method in guesses:
                        need(mask == y ^ (h if guesses[method] else 0), "map")
                    if mask is None:
                        need(
                            method in ("raw", "program") and r["usable"] == 0,
                            "missing mask",
                        )
                        score, hit = None, 0
                    else:
                        need(type(mask) is int and 0 <= mask < 2 ** g["n"], "bit range")
                        x = mask ^ (h if t else 0)
                        score = d.prev.cut(x, g["edges"])
                        hit = int(x in opt)
                        need(score <= optimum and hit == int(score == optimum), "score")
                    v.update(
                        {
                            method + "_mask": mask,
                            method + "_score": score,
                            method + "_hit": hit,
                        }
                    )
                decisions.append(v)
        if not (i + 1) % 48:
            print("GRADED", i + 1, flush=True)
    return requests, decisions, questions


def budget(cells, col):
    inputs = {k: col(k + "_prompt") for k in ("full", *OUTS)}
    outputs = {k: col(k + "_output") for k in inputs}
    costs = {k: v + outputs[k] for k, v in inputs.items()}
    need(
        all(np.all(v > 0) for v in (*inputs.values(), *outputs.values())),
        "token counters",
    )
    keys = list(costs)
    amount = np.stack([costs[k].sum(axis=1) for k in keys], axis=1)
    groups = np.array(
        [[i for i, c in enumerate(cells) if c == cell] for cell in sorted(set(cells))]
    )
    random = np.random.default_rng(153)
    draws = []
    for _ in range(100):
        idx = random.integers(24, size=(100, 24, 24))
        a = amount[groups[np.arange(24)[:, None], idx]].sum((1, 2))
        draws.append(100 * (1 - a / a[:, 0:1]))
    ci = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return {
        k: dict(
            prompt=int(inputs[k].sum()),
            output=int(outputs[k].sum()),
            total=int(costs[k].sum()),
            mean=float(costs[k].mean()),
            fewer=int((costs[k] < costs["full"]).sum()),
            saving=float(100 * (1 - costs[k].sum() / costs["full"].sum())),
            ci=ci[:, i].tolist(),
        )
        for i, k in enumerate(keys)
    }


def summary(graphs, prompts, trials):
    ix = {(r["graph"], r["opposite"]): r for r in prompts}
    by = {(r["graph"], r["opposite"], r["seed"]): r for r in trials}
    need(
        len(ix) == len(prompts) == N * 2
        and len(by) == len(trials) == N * 2 * len(SEEDS),
        "complete grid",
    )
    names = sorted(graphs)
    cells = cell_list(graphs)
    need(len(set(cells)) == 24 and set(Counter(cells).values()) == {24}, "strata")

    def col(k):
        return np.array([[ix[g, t][k] for t in (0, 1)] for g in names], np.int64)

    difficult = col("first_bit")[:, 0]
    need(
        difficult.sum() == N // 2 and (difficult == 1 - col("first_bit")[:, 1]).all(),
        "order controls",
    )
    totals = {}
    rates = {}
    baseline = np.array(
        [[[by[g, t, z]["known_hit"] for z in SEEDS] for t in (0, 1)] for g in names],
        np.int64,
    )
    for method in (*METHODS, TRUTH):
        h = np.array(
            [
                [[by[g, t, z][method + "_hit"] for z in SEEDS] for t in (0, 1)]
                for g in names
            ],
            np.int64,
        )
        rates[method] = 100.0 * h.reshape(N, -1)
        m = totals[method] = dict(
            hits=int(h.sum()),
            percent=float(100 * h.mean()),
            both=int(h.min(1).sum()),
            by_meaning=h.sum((0, 2)).tolist(),
            by_order=[int(h[difficult == i].sum()) for i in (0, 1)],
            by_wording=[
                int(h[[j for j, c in enumerate(cells) if c[2] == w]].sum())
                for w in range(4)
            ],
        )
        if method not in ("raw", "program", TRUTH):
            v = col(method + "_bit")
            right = v == np.array([0, 1])
            m.update(
                correct=int(right.sum()),
                lost=int((baseline * (~right[:, :, None])).sum()),
                accidental=int((h * (~right[:, :, None])).sum()),
                pairs=int(right.all(1).sum()),
                switches=int((v[:, 0] != v[:, 1]).sum()),
            )
    need(
        totals["blind"]["both"] == 0 and totals["first"]["correct"] == N,
        "negative controls",
    )
    a, b = rates["factor4"], rates["factor2"]
    tests = paired(
        cells,
        [
            a - 50,
            a - rates["program"],
            a - rates["direct4"],
            a - b,
            b - rates["direct2"],
            b - rates["program"],
        ],
        names=d.TESTS,
        seed=153,
    )
    return dict(
        templates=N,
        requests=len(prompts),
        trials=len(trials),
        totals=totals,
        tests=tests,
        cost=budget(cells, col),
        programs={
            k: col(k).sum(axis=0).tolist() for k in ("parsed", "usable", "equivalent")
        },
    )


def score():
    graphs = start()
    answers = references(graphs)
    prompts, trials, items = grade(graphs, answers)
    need(len(items) == len(prompts) * len(QUERY), "specific queries")
    stats = summary(graphs, prompts, trials)
    TARGET.mkdir(exist_ok=True)
    for key, rows in (("requests", prompts), ("decisions", trials), ("queries", items)):
        table(TARGET / (key + ".csv"), rows)
    for file, payload in (("graphs.json", graphs), ("optima.json", answers)):
        sealed(TARGET / file, payload)
    checks = {f: digest(TARGET / f) for f in FILES}
    print(
        "RESULT",
        sealed(
            REPORT,
            dict(
                panel=s.PANEL,
                reference=s.REFERENCE,
                freeze=digest(s.FROZEN),
                checks=checks,
                results=stats,
            ),
        ),
    )
    print(stats["tests"])


FILES = ("graphs.json", "optima.json", "requests.csv", "queries.csv", "decisions.csv")
NOTE = """# Opposite meanings on unseen graphs

Each graph has two instructions. Keep the pair together for inference on
statistical effects. A model receives one request at a time. Its output
can depend on the order of words. The bag of tokens is fixed within a pair
for each prompt. Graphs.json records the numeric graph without a convention,
and optima.json records the full set of optimal display masks, bit i for site i.
A switch mask x gives displays x XOR group when opposite is 1, x otherwise,
up to a global flip that leaves the cut unchanged.

Requests.csv contains the prompts, full outputs and semantic choices.
Queries.csv contains all separate word queries. Each choice compares the
right logit minus the left logit, with ties going left. Output counts charge
one token per query. For pair, apply the logged option order to the choice.
For direct2 compare d11 with d10. For direct4 compare d11+d00 with d10+d01.
For factor2 compare the signs for P1 and Q1. For factor4 compare the signs
of P1-P0 and Q1-Q0. The positive sign denotes the second word. Casting the
two signs as bits, their XOR predicts opposite. The base_ prefix indicates
the checkpoint without adapters, with the same prompts. First takes the
first state name in each rule. Reverse flips the factor4 decision.

Decisions.csv contains all returned switch masks, original scores and exact
hits at all 16 seeds. The known row uses the given convention. A missing
full program receives zero credit. Summary.json contains the six graph-level
tests. Rows in by_order separate matching and mismatching first settings.
Cost savings count both directions of model tokens versus the full request.
"""


def export():
    r = load(REPORT)
    need(
        r["panel"] == s.PANEL
        and r["freeze"] == digest(s.FROZEN)
        and r["checks"] == {f: digest(TARGET / f) for f in FILES},
        "release",
    )
    (TARGET / "README.md").write_text(NOTE, encoding="utf-8", newline="\n")
    sealed(TARGET / "summary.json", r["results"])
    paths = (*FILES, "README.md", "summary.json")
    checks = "".join(digest(TARGET / f) + "  " + f + "\n" for f in paths)
    part = OUTPUT.with_suffix(".part")
    with ZipFile(part, "w", ZIP_DEFLATED) as z:
        for f in (*paths, "SHA256SUMS"):
            contents = (
                checks.encode() if f == "SHA256SUMS" else (TARGET / f).read_bytes()
            )
            z.writestr(
                ZipInfo(f, date_time=(2027, 1, 2, 0, 0, 0)),
                contents,
                compress_type=ZIP_DEFLATED,
            )
    if OUTPUT.exists():
        need(digest(OUTPUT) == digest(part), "release mismatch")
        part.unlink()
    else:
        part.replace(OUTPUT)
    print("ARCHIVE", digest(OUTPUT), OUTPUT.stat().st_size)
