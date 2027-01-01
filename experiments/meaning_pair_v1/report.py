"""Evaluate decisions against the true display state, counting both prompts and outputs."""

from collections import Counter
import csv, json
import os
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

import numpy as np
from experiments.chain_scale_v1.report import paired, cell_list
from . import design as d, study as s
from .study import (
    ROOT,
    REPORT,
    FROZEN,
    METHODS,
    TAGS,
    N,
    SEEDS,
    load,
    digest,
    need,
    sealed,
    value_digest,
    core,
)

TARGET = ROOT / "tables"
OUTPUT = ROOT / "pbit_meaning.zip"


def check_pair(g, pair):
    a, b = pair
    name = a["graph"]
    need(
        b["graph"] == name and s.group_mask(a) == s.group_mask(b) == d.group(name, g),
        "matching groups",
    )
    h = s.group_mask(a)
    need(
        d.cut(h, g["edges"]) % 2 == 1
        and Counter(d.short(a).split()) == Counter(d.short(b).split()),
        "parity or word count",
    )
    need(a["order"] == b["order"] and a["shard"] == b["shard"], "presentation")
    need({a["id"], b["id"]} == {d.label(name, t) for t in range(2)}, "paired labels")
    return h


def check_program(g, h, t, m):
    if m is None:
        return False
    from experiments.chain_witness_v1.certificate import normalized, reward

    weights = normalized(reward(fields(m)))
    expected = [[i, j, 1 - 2 * t * (((h >> i) ^ (h >> j)) & 1)] for i, j in g["edges"]]
    return weights == expected


from experiments.paper_evidence_v1.questions import fields


def grade():
    need(FROZEN.is_file(), "lock decisions first")
    frozen = load(FROZEN)
    graphs = d.source()
    need(set(graphs) == set(frozen["rows"]), "all decisions")
    ref = d.prior.OUT / "optima.json"
    need(digest(ref) == load(d.prior.LOCK)["optima"], "reference lock")
    answers = load(ref)
    prompts = []
    outcomes = []
    for i, (name, pair, physical, pred, config) in enumerate(s.jobs()):
        g = graphs[name]
        h = check_pair(g, pair)
        path = ROOT / "decisions" / (name + ".json")
        need(digest(path) == frozen["rows"][name], "changed decision")
        result = core.f.read(path, config)
        optimal = set(answers["n" + name])
        optimum = d.cut(next(iter(optimal)), g["edges"])
        need(not optimal.intersection({k ^ h for k in optimal}), "common optimum")
        for c in pair:
            k = c["id"]
            t = int(k == d.label(name, 1))
            p = pred[k]
            r = result[k]
            details = p["program"]
            m = details["value"]["model"]
            a, b, kind = core.study.contract(c, m)
            need(
                r["parsed"] == int(m is not None)
                and r["usable"] == int(a is not None)
                and r["kind"] == kind,
                "program",
            )
            guesses = {z: p["choices"][z]["option"] ^ c["order"] for z in TAGS}
            guesses.update(reverse=1 - guesses["fresh"], blind=0)
            row = dict(
                graph=name,
                request=k,
                wording=g["wording"],
                n=g["n"],
                density=g["density"],
                shard=c["shard"],
                group=h,
                opposite=t,
                order=c["order"],
                optimum=optimum,
                question=c["question"],
                compact=d.short(c),
                general=d.panel.preflight.prompt(c),
                compact_prompt=p["choices"]["base"]["prompt"],
                compact_output=1,
                full_prompt=details["prompt_tokens"],
                full_output=details["completion_tokens"],
                draft=details["value"]["raw"],
                program=json.dumps(m, separators=(",", ":")),
                parsed=r["parsed"],
                usable=r["usable"],
                feedback=kind,
                equivalent=int(check_program(g, h, t, b)),
            )
            for z in TAGS:
                v = p["choices"][z]
                row.update(
                    {
                        z + "_A": v["logits"][0],
                        z + "_B": v["logits"][1],
                        z + "_choice": v["option"],
                        z + "_meaning": guesses[z],
                        z + "_correct": int(guesses[z] == t),
                    }
                )
            prompts.append(row)
            for j, seed in enumerate(SEEDS):
                values = {z: r["answers"][z][j] for z in METHODS}
                for z, guess in guesses.items():
                    need(
                        values[z] == physical[j] ^ (h if guess else 0),
                        "choice to decision",
                    )
                values["known"] = physical[j] ^ (h if t else 0)
                out = dict(
                    graph=name, request=k, opposite=t, seed=seed, optimal=optimum
                )
                for z, x in values.items():
                    if x is None:
                        need(
                            z in ("program", "raw") and not r["usable"],
                            "missing decision",
                        )
                        score = None
                        hit = 0
                    else:
                        need(type(x) is int and 0 <= x < 2 ** g["n"], "mask")
                        displays = x ^ (h if t else 0)
                        score = d.cut(displays, g["edges"])
                        hit = int(displays in optimal)
                        need(
                            score <= optimum and hit == int(score == optimum),
                            "true optimum",
                        )
                    out.update({z + "_mask": x, z + "_score": score, z + "_hit": hit})
                need(out["fresh_hit"] + out["reverse_hit"] <= 1, "opposite choice")
                outcomes.append(out)
        need(
            prompts[-1]["full_prompt"] == prompts[-2]["full_prompt"]
            and prompts[-1]["compact_prompt"] == prompts[-2]["compact_prompt"],
            "matched prompts",
        )
        if (i + 1) % 96 == 0:
            print("SCORED", i + 1, flush=True)
    return graphs, prompts, outcomes


def summarize(graphs, prompts, outcomes):
    ix = {(r["graph"], int(r["opposite"])): r for r in prompts}
    runs = {(r["graph"], int(r["opposite"]), int(r["seed"])): r for r in outcomes}
    need(
        len(runs) == len(outcomes) == N * 2 * len(SEEDS)
        and len(ix) == len(prompts) == N * 2,
        "complete input",
    )
    names = sorted(graphs)

    def col(k):
        return np.array([[int(ix[name, t][k]) for t in (0, 1)] for name in names])

    def hits(m):
        return np.array(
            [
                [[int(runs[name, t, z][m + "_hit"]) for z in SEEDS] for t in (0, 1)]
                for name in names
            ],
            np.int64,
        )

    allhits = {m: hits(m) for m in (*METHODS, "known")}
    need((allhits["blind"].sum(1) <= 1).all(), "blind bound")
    totals = {}
    cells = cell_list(graphs)
    made = {}
    for m, h in allhits.items():
        rate = made[m] = h.reshape(N, -1) * 100.0
        totals[m] = dict(
            hits=int(h.sum()),
            percent=float(rate.mean()),
            both=int(h.min(axis=1).sum()),
            by_meaning=h.sum(axis=(0, 2)).tolist(),
            by_wording=[
                int(h[[i for i, c in enumerate(cells) if c[2] == f]].sum())
                for f in range(4)
            ],
        )
        if m in TAGS:
            correct = col(m + "_correct")
            option = col(m + "_choice")
            totals[m].update(
                correct=int(correct.sum()),
                pairs=int(correct.min(1).sum()),
                by_option=[
                    int(correct[(col("order") ^ np.asarray([0, 1])) == a].sum())
                    for a in range(2)
                ],
                switches=int(np.sum(option[:, 0] != option[:, 1])),
            )
    tests = paired(
        cells,
        [
            made["fresh"] - 50,
            *[made["fresh"] - made[z] for z in ("program", "sft", "base")],
        ],
        names=d.TESTS,
        seed=147,
    )
    counts = {
        k: int(col(k).sum())
        for k in (
            "compact_prompt",
            "compact_output",
            "full_prompt",
            "full_output",
            "usable",
            "parsed",
            "equivalent",
        )
    }
    full = col("full_prompt") + col("full_output")
    compact = col("compact_prompt") + col("compact_output")
    need(np.all(full > 0) and np.all(compact > 0), "language cost")
    counts.update(
        full=int(full.sum()),
        compact=int(compact.sum()),
        saving=float(100 * (1 - compact.sum() / full.sum())),
        fewer=int((compact < full).sum()),
    )
    rng = np.random.default_rng(147)
    groups = np.array(
        [[j for j, c in enumerate(cells) if c == k] for k in sorted(set(cells))]
    )
    values = []
    for _ in range(100):
        draw = rng.integers(0, 24, (100, 24, 24))
        q = groups[np.arange(24)[:, None], draw]
        values.extend(
            100 * (1 - compact.sum(1)[q].sum((1, 2)) / full.sum(1)[q].sum((1, 2)))
        )
    counts["ci"] = np.quantile(values, [0.025, 0.975]).tolist()
    return dict(
        n=N,
        requests=2 * N,
        trials=N * 2 * len(SEEDS),
        totals=totals,
        tests=tests,
        counts=counts,
    )


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def score():
    graphs, prompts, outcomes = grade()
    stats = summarize(graphs, prompts, outcomes)
    TARGET.mkdir(exist_ok=True)
    table(TARGET / "requests.csv", prompts)
    table(TARGET / "decisions.csv", outcomes)
    r = dict(
        panel=s.PANEL,
        freeze=digest(FROZEN),
        requests_sha=digest(TARGET / "requests.csv"),
        answers_sha=digest(TARGET / "decisions.csv"),
        **stats,
    )
    print("RESULT", sealed(REPORT, r))
    print(stats["totals"])
    print(stats["tests"])
    print(stats["counts"])


KEY = """# Paired meanings

Every graph has two switch instructions. The two meanings have the
same bag of tokens and disjoint optimum sets. The graph and all canonical
optimal bit masks are in pbit_chain.zip. Here, requests.csv includes all
questions, unwrapped prompts, raw general responses and parsed models.
The compact interface compares two token logits (A or B). The option
order is recorded as 0 if A means same, 1 if A means different.
The meaning is the XOR of this position and the selected option index.
Prompt counts include the chat template. The constrained choice costs
one output token. Base has no adapter, sft uses the initial adapter, fresh
the continued adapter. The general writer always uses the continued one.

In decisions.csv, mask is an assignment to the switches, least significant
bit first. Score counts edges that connect different physical states.
Use the group mask to toggle type Q settings when opposite=1. Unknown
answers are left blank and receive zero credit. Program is the corrected
general program, raw has its original coefficients. Blind ignores label
order, reverse flips the compact choice, and known gets the correct rule.
All three compact readers reuse the same physical-coordinate search.
The same graph and search seed are used for both requests. Summary
intervals and tests resample whole graphs. Both counts successes on both
members within a graph and seed. Pairs counts correct identification of
both instructions within a graph.
"""


def export():
    report = load(REPORT)
    need(
        report["panel"] == s.PANEL
        and report["freeze"] == digest(FROZEN)
        and report["requests_sha"] == digest(TARGET / "requests.csv")
        and report["answers_sha"] == digest(TARGET / "decisions.csv"),
        "report provenance",
    )
    bare = {
        k: report[k] for k in ("n", "requests", "trials", "totals", "tests", "counts")
    }
    (TARGET / "summary.json").write_text(
        json.dumps(bare) + "\n", encoding="utf-8", newline="\n"
    )
    (TARGET / "README.md").write_text(KEY, encoding="utf-8", newline="\n")
    files = ["README.md", "summary.json", "requests.csv", "decisions.csv"]
    (TARGET / "SHA256SUMS").write_text(
        "".join(digest(TARGET / f) + "  " + f + "\n" for f in files),
        encoding="ascii",
        newline="\n",
    )
    partial = OUTPUT.with_suffix(".part")
    with ZipFile(partial, "w", ZIP_DEFLATED) as z:
        for f in [*files, "SHA256SUMS"]:
            z.writestr(
                ZipInfo(f, date_time=(2027, 1, 2, 0, 0, 0)),
                (TARGET / f).read_bytes(),
                compress_type=ZIP_DEFLATED,
            )
    if OUTPUT.exists():
        need(digest(OUTPUT) == digest(partial), "changed export")
        partial.unlink()
    else:
        os.replace(partial, OUTPUT)
    print("ARCHIVE", digest(OUTPUT), OUTPUT.stat().st_size)
