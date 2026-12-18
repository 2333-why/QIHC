"""Score frozen decisions separately, keeping oracle outcomes diagnostic only."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import os, sys
import numpy as np
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    value_digest,
    worker_lock,
)
from experiments.paper_v1.score import parent, inputs, evaluate_one, paired, BASE
from experiments.sampler_transfer_v1.search import endpoints
from .study import path, OUT, PLAN, verify, SEEDS, WAVES
from .methods import FEEDBACK, SEARCH, repair


def score(row):
    c = row["case"]
    file = path("scores", c)
    pp = path("predictions", c)
    if file.exists():
        if load(file)["prediction"] != digest(pp):
            raise ValueError("stale decisions")
        return
    pred = load(pp)
    if pred["manifest"] != digest(PLAN):
        raise ValueError("stale manifest")
    ip = parent.file("inputs", c)
    if digest(ip) != inputs()[str(ip.relative_to(parent.RUN))]:
        raise ValueError("reference changed")
    ref = load(ip)["reference"]
    cache = load(BASE / "scores" / (c["id"] + ".json"))

    def bits(r):
        return [
            int(r["hit"]),
            int(r["feasible"]),
            int(r.get("status") == "reference_unknown"),
        ]

    memo = {}

    def check(x):
        if x is None:
            return [0, 0, 0]
        if tuple(x) not in memo:
            memo[tuple(x)] = bits(evaluate_one(c, ref, dict(x=x, status="evaluated")))
        return memo[tuple(x)]

    def pt(m, s):
        if m is None:
            return check(None)
        old = cache.get(value_digest(m), {}).get(f"pt/{s}")
        if old is not None:
            return bits(old)
        return check(endpoints(m, "pt", c["id"], s)["repaired"])

    results = defaultdict(list)
    branches = {}
    for s in SEEDS:
        a = pt(row["a"], s)
        b = pt(row["b"], s) if row["b"] else a
        for arm in FEEDBACK:
            results[arm].append([a, b][pred["feedback"]["actions"][arm]])
        results["candidate_union"].append(max(a[0], b[0]))
        if not row["a"]:
            for arm in SEARCH:
                results[arm].append(check(None))
            results["block_union"].append(0)
            continue
        ep = row["ends"][str(s)]
        plan = pred["control"][str(s)]
        raw = check(ep["raw"])
        fixed = check(ep["repaired"])
        results["raw"].append(raw)
        results["fixed"].append(fixed)
        grid = []
        if plan["status"] == "ranked":
            for block in plan["sets"]:
                r = repair(row["a"], ep["prefix"], block, c["id"], s)
                if ep["prefix_evaluations"] + r["charged"] != ep["evaluations"]:
                    raise ValueError("budget")
                grid.append(dict(r, score=check(r["x"])))
        branches[str(s)] = grid
        for arm in SEARCH[2:]:
            results[arm].append(grid[plan["choices"][arm]]["score"] if grid else fixed)
        results["block_union"].append(
            max((g["score"][0] for g in grid), default=fixed[0])
        )
    save(
        file,
        dict(
            prediction=digest(pp),
            scores=results,
            branches=branches,
            questions=len(row["questions"]),
            actions=pred["feedback"]["actions"],
            decisions=[
                dict(status=p["status"], choices=p["choices"])
                for p in pred["control"].values()
            ],
            calls=len(pred["calls"]),
            tokens=sum(q["input"] for q in pred["calls"]),
            overflows=sum(q.get("overflow", False) for q in pred["calls"]),
            seconds=pred["seconds"],
        ),
    )


def group(pairs, n):
    cases, rows = zip(*pairs)
    if n == 36:
        arms, focus, controls, oracle = (
            FEEDBACK,
            "witness",
            ("base", "text", "swapped", "alternate", "blind"),
            "candidate_union",
        )
    else:
        arms, focus, controls, oracle = (
            SEARCH,
            "llm",
            ("fixed", "rule", "random", "shuffled", "raw"),
            "block_union",
        )
    arrays = {k: np.asarray([r["scores"][k] for r in rows]) for k in arms}
    hits = {k: v[:, :, 0] for k, v in arrays.items()}
    comparisons = [(focus, k) for k in controls]
    if n == 37:
        comparisons.append(("rule", "fixed"))
    diffs = {}
    for a, b in comparisons:
        d = hits[a] - hits[b]
        diffs[a + " vs " + b] = dict(
            paired(cases, d.mean(1)), different=int(np.count_nonzero(d))
        )
    detail = {}
    if n == 36:
        detail.update(
            probed=sum(r["questions"] > 0 for r in rows),
            questions=sum(r["questions"] for r in rows),
            switches={a: sum(r["actions"][a] for r in rows) for a in arms},
            decision_changes=sum(
                r["actions"]["witness"] != r["actions"]["text"] for r in rows
            ),
        )
    else:
        actions = [p for r in rows for p in r["decisions"]]
        selected = [
            r["branches"][str(s)][p["choices"]["llm"]]
            for r in rows
            for s, p in zip(SEEDS, r["decisions"])
            if p["status"] == "ranked"
        ]
        detail.update(
            status=dict(Counter(p["status"] for p in actions)),
            different_rule=sum(
                p["choices"].get("llm") != p["choices"].get("rule") for p in actions
            ),
            distinct=sum(g["distinct"] for g in selected),
            exhaustive=sum(g["exhaustive"] for g in selected),
        )
    return dict(
        n=len(cases),
        repeats=3 * len(cases),
        hits={k: int(v.sum()) for k, v in hits.items()},
        feasible={k: int(v[:, :, 1].sum()) for k, v in arrays.items()},
        unknown={k: int(v[:, :, 2].sum()) for k, v in arrays.items()},
        oracle_hits=sum(sum(r["scores"][oracle]) for r in rows),
        contrasts=diffs,
        diagnostics=detail,
        shared_cost={
            k: sum(r[k] for r in rows)
            for k in ("calls", "tokens", "overflows", "seconds")
        },
    )


def report(rows, m):
    records = [(r["case"], load(path("scores", r["case"]))) for r in rows]
    reports = []
    family = []
    for n in (36, 37):
        groups = {}
        for ds in ("nlco", "dcp"):
            sub = [p for p in records if p[0]["dataset"] == ds]
            groups[ds] = group(sub, n)
            if n == 36:
                filt = [p for p in sub if p[1]["questions"]]
                if filt:
                    groups[ds + "_probed"] = group(filt, n)
        family.extend(list(groups["nlco"]["contrasts"].values())[: 3 if n == 36 else 4])
        reports.append(
            dict(
                experiment=f"E005-1.{n}",
                code=m["revision"],
                manifest=digest(PLAN),
                cases=len(rows),
                complete=len(rows) == 990,
                groups=groups,
            )
        )
    if len(rows) == 990:
        adjusted = 0
        for i, r in enumerate(sorted(family, key=lambda z: z["p"])):
            adjusted = max(adjusted, min(1.0, (len(family) - i) * r["p"]))
            r["holm"] = adjusted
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
            {ds: r["groups"][ds]["hits"] for ds in ("nlco", "dcp")},
            digest(dest),
            flush=True,
        )


def main(limit):
    if limit not in WAVES:
        raise ValueError("unregistered wave")
    with worker_lock(OUT / "score.lock"):
        m, rows = verify()
        rows = rows[:limit]
        if not all(path("predictions", r["case"]).exists() for r in rows):
            raise ValueError("incomplete predictions")
        with ProcessPoolExecutor(
            max_workers=int(os.environ.get("QIHC_CPU_WORKERS", "8"))
        ) as pool:
            for i, _ in enumerate(pool.map(score, rows), 1):
                if i % 100 == 0:
                    print("scored", i)
        report(rows, m)


if __name__ == "__main__":
    main(int(sys.argv[1]))
