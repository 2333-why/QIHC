"""Reference checks run only after predictions have been saved for an entire wave."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from functools import lru_cache
import os, sys
import numpy as np
from qihc.experiment_runtime.storage import (
    load,
    save,
    value_digest,
    digest,
    worker_lock,
)
from experiments.paper_v1.score import parent, paired, evaluate_one, inputs
from experiments.intervention_replay_v1.control import fit, SRC
from experiments.trained_sampler_v1.data import prompt
from .study import BASE, OUT, PLAN, SEEDS, ARMS, WAVES, file, verify, endpoints
from .methods import guided


@lru_cache(None)
def ridge():
    if digest(SRC / "train.json") != load(PLAN)["ridge"]:
        raise ValueError("training changed")
    return fit(load(SRC / "train.json"))


def score(row):
    c = row["case"]
    path = file("scores", c)
    pp = file("predictions", c)
    if path.exists():
        if load(path)["prediction"] != digest(pp):
            raise ValueError("predictions changed")
        return
    p = load(pp)
    ip = parent.file("inputs", c)
    if digest(ip) != inputs()[str(ip.relative_to(parent.RUN))]:
        raise ValueError("input changed")
    ref = load(ip)["reference"]
    cache = load(BASE / "scores" / (c["id"] + ".json"))
    memo = {}

    def check(x):
        k = tuple(x) if x is not None else None
        if k not in memo:
            memo[k] = evaluate_one(
                c,
                ref,
                dict(x=x, status="evaluated" if x is not None else "input_invalid"),
            )
        return memo[k]

    arms = dict(row["models"])
    for a in ARMS:
        r = p["edits"].get(a, {})
        arms[a] = r.get("model")
        arms[a + "_pre"] = r.get("candidate", arms[a])
    result = {}

    def append(name, r):
        result.setdefault(name, []).append(
            [
                int(r["hit"]),
                int(r["feasible"]),
                int(r.get("status") == "reference_unknown"),
            ]
        )

    computed = {}
    for a, m in arms.items():
        h = value_digest(m)
        for s in SEEDS:
            tag = f"pt/{s}"
            if (h, s) not in computed:
                entry = cache.get(h, {}).get(tag)
                if entry is None:
                    x = endpoints(m, "pt", c["id"], s)["repaired"] if m else None
                    entry = check(x)
                computed[h, s] = entry
            append(a, computed[h, s])
    actions = {}
    for a in ("compile", "text", "true"):
        m = arms[a]
        for s in SEEDS:
            if m is None:
                for choice in ("raw", "fixed", "ridge", "rule", "llm", "shuffle"):
                    append(a + "/" + choice, check(None))
                continue
            branch = p["branches"][value_digest(m)][str(s)]
            ep, plan = branch["end"], branch["plan"]
            x = ep["prefix"]
            use = ridge()(prompt(m, "pbit", x)) >= 0.5
            actions[a + str(s)] = [
                plan["status"],
                int(use),
                plan["llm"] != plan["rule"],
            ]
            append(a + "/raw", check(ep["raw"]))
            append(a + "/fixed", check(ep["repaired"]))
            append(a + "/ridge", check(ep["repaired" if use else "raw"]))
            for choice in ("rule", "llm", "shuffle"):
                if plan["status"] == "ranked" or (
                    plan["status"] == "overflow" and choice == "rule"
                ):
                    y, used = guided(m, x, plan[choice], c["id"], s)
                    if used + ep["prefix_evaluations"] != ep["evaluations"]:
                        raise ValueError("budget mismatch")
                else:
                    y = ep["repaired"]
                append(a + "/" + choice, check(y))
    save(
        path,
        dict(
            scores=result,
            actions=actions,
            edit={k: v["action"] for k, v in p["edits"].items()},
            prediction=digest(pp),
            calls=len(p["calls"]),
            tokens=sum(q["output"] for q in p["calls"]),
            input_tokens=sum(q["input"] for q in p["calls"]),
            seconds=p["elapsed"],
            overflows=sum(q.get("overflow", False) for q in p["calls"]),
        ),
    )


def config(n):
    if n == 33:
        return ["compile", "self", "double", *ARMS, *[a + "_pre" for a in ARMS]], [
            ("true", a)
            for a in ("text", "shuffle", "compile", "self", "double", "true_pre")
        ] + [("true_pre", "text_pre"), ("true_pre", "shuffle_pre")]
    if n == 34:
        names = [
            "compile/" + a for a in ("raw", "fixed", "ridge", "rule", "shuffle", "llm")
        ]
        return names, [
            ("compile/llm", k)
            for k in (
                "compile/fixed",
                "compile/ridge",
                "compile/rule",
                "compile/shuffle",
                "compile/raw",
            )
        ]
    return [
        a + "/" + b for a in ("text", "true") for b in ("fixed", "llm", "rule", "ridge")
    ], [
        ("true/llm", k)
        for k in ("text/llm", "true/fixed", "true/rule", "true/ridge", "text/fixed")
    ]


def group(subset, n):
    cases, rows = zip(*subset)
    names, tests = config(n)
    data = {a: np.array([r["scores"][a] for r in rows]) for a in names}
    avg = {a: v[:, :, 0].mean(1) for a, v in data.items()}
    contrasts = {a + " vs " + b: paired(cases, avg[a] - avg[b]) for a, b in tests}
    if n == 35:
        contrasts["interaction"] = paired(
            cases,
            avg["true/llm"] - avg["true/fixed"] - avg["text/llm"] + avg["text/fixed"],
        )
    return dict(
        n=len(rows),
        repeats=len(rows) * 3,
        hits={a: int(v[:, :, 0].sum()) for a, v in data.items()},
        feasible={a: int(v[:, :, 1].sum()) for a, v in data.items()},
        unknown={a: int(v[:, :, 2].sum()) for a, v in data.items()},
        contrasts=contrasts,
        edits={
            a: dict(Counter(r["edit"].get(a, "missing_draft") for r in rows))
            for a in ARMS
        },
        plans={
            a: dict(
                Counter(
                    v[0]
                    for r in rows
                    for k, v in r["actions"].items()
                    if k.startswith(a)
                )
            )
            for a in ("compile", "text", "true")
        },
        llm_different_from_rule=sum(
            int(v[2])
            for r in rows
            for k, v in r["actions"].items()
            if k.startswith("compile")
        ),
        cost_shared={
            k: sum(r[k] for r in rows)
            for k in ("seconds", "tokens", "input_tokens", "calls", "overflows")
        },
    )


def report(rows, m):
    values = [(r, load(file("scores", r["case"]))) for r in rows]
    reports = []
    family = []
    for n in (33, 34, 35):
        groups = {}
        for ds in ("nlco", "dcp"):
            subset = [(r["case"], v) for r, v in values if r["case"]["dataset"] == ds]
            groups[ds] = group(subset, n)
            if n == 33:
                valid = [
                    (r["case"], v)
                    for r, v in values
                    if r["case"]["dataset"] == ds and r["valid"]
                ]
                if valid:
                    groups[ds + "_valid"] = group(valid, n)
            if ds == "nlco":
                for key, v in list(groups[ds]["contrasts"].items())[
                    : {33: 2, 34: 4, 35: 2}[n]
                ]:
                    family.append(v)
        reports.append(
            dict(
                experiment="E005-1." + str(n),
                revision=m["revision"],
                manifest=digest(PLAN),
                cases=len(rows),
                complete=len(rows) == 990,
                groups=groups,
            )
        )
    # Single family for the eight named NLCO contrasts. Snapshots are descriptive.
    if len(rows) == 990:
        p = 0
        for i, r in enumerate(sorted(family, key=lambda r: r["p"])):
            p = max(p, min(1, r["p"] * (len(family) - i)))
            r["holm"] = p
    for r in reports:
        dest = (
            OUT
            / r["experiment"]
            / ("report.json" if r["complete"] else f"snapshot_{len(rows)}.json")
        )
        save(dest, r)
        print(
            r["experiment"],
            len(rows),
            {k: v["hits"] for k, v in r["groups"].items() if k in ("nlco", "dcp")},
            digest(dest),
            flush=True,
        )


def main(limit):
    if limit not in WAVES:
        raise ValueError("unknown wave")
    with worker_lock(OUT / "score.lock"):
        m, rows = verify()
        rows = rows[:limit]
        if not all(file("predictions", r["case"]).exists() for r in rows):
            raise ValueError("wave not ready")
        with ProcessPoolExecutor(
            max_workers=int(os.getenv("QIHC_CPU_WORKERS", "8"))
        ) as pool:
            for i, _ in enumerate(pool.map(score, rows), 1):
                if i % 100 == 0:
                    print("scored", i)
        report(rows, m)


if __name__ == "__main__":
    main(int(sys.argv[1]))
