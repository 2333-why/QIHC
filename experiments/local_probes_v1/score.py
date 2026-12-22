"""Evaluate cached decisions separately for each experiment and registered wave."""

import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments.paper_v1.score import evaluate_one, inputs, parent, paired
from experiments.sampler_transfer_v1.search import endpoints
from experiments.feedback_routing_v1.score import holm
from .study import (
    control,
    path,
    root,
    old,
    verify,
    PLAN,
    SEEDS,
    PARENT,
    load,
    save,
    digest,
    worker_lock,
)

ARMS = {
    40: ("base", "text", "swapped", "real", "always_patch", "whole"),
    41: (
        "fixed",
        "blind",
        "swapped",
        "rule",
        "random",
        "cycle",
        "real",
        "raw",
        *control.OPS,
    ),
}
PRIMARY = {
    40: ("base", "text", "swapped"),
    41: ("fixed", "blind", "swapped", "rule", "random", "cycle"),
}


def score(item):
    n, r, h = item
    pp = path(n, "predictions", r)
    dest = path(n, "scores", r)
    binding = digest(pp)
    if dest.exists():
        if load(dest)["prediction"] != binding:
            raise ValueError("stale score")
        return
    pred = load(pp)
    if pred["manifest"] != h:
        raise ValueError("manifest")
    dec = pred["result"]
    c = r["case"]
    prior = load(old.path("scores", c))
    pf = old.path("predictions", c)
    if prior["prediction"] != digest(pf) or load(pf)["manifest"] != PARENT:
        raise ValueError("prior")
    prev = prior["scores"]
    ip = parent.file("inputs", c)
    if digest(ip) != inputs()[str(ip.relative_to(parent.RUN))]:
        raise ValueError("reference")
    ref = load(ip)["reference"]
    memo = {}

    def bits(x):
        if tuple(x) not in memo:
            z = evaluate_one(c, ref, dict(x=x, status="evaluated"))
            memo[tuple(x)] = [
                int(z["hit"]),
                int(z["feasible"]),
                int(z.get("status") == "reference_unknown"),
            ]
        return memo[tuple(x)]

    out = defaultdict(list)
    choices = []
    if n == 40:
        out["base"] = prev["base"]
        out["whole"] = prev["witness"]
        proposal = r["proposal"]
        patch = (
            [
                bits(endpoints(proposal["model"], "pt", c["id"], s)["repaired"])
                for s in SEEDS
            ]
            if proposal
            else prev["base"]
        )
        out["always_patch"] = patch
        for arm, v in dec["actions"].items():
            out[arm] = patch if v else prev["base"]
        if proposal:
            choices.append(dec["actions"])
    else:
        for i, s in enumerate(SEEDS):
            fixed = prev["fixed"][i]
            p = r["pilots"].get(str(s))
            if p is None:
                for arm in ARMS[n]:
                    out[arm].append(prev["raw"][i] if arm == "raw" else fixed)
                continue
            if r["ends"][str(s)]["prefix_evaluations"] + 4 * 16 + 6 * 32 != 2048:
                raise ValueError("budget")
            d = dec[str(s)]["actions"]
            choices.append(d)
            ends = [bits(control.finish(r["a"], p, c["id"], s, j)) for j in range(4)]
            out["fixed"].append(fixed)
            out["raw"].append(prev["raw"][i])
            out["cycle"].append(bits(control.finish(r["a"], p, c["id"], s, "cycle")))
            for arm, v in zip(control.OPS, ends):
                out[arm].append(v)
            for arm, v in d.items():
                out[arm].append(ends[v])
    if set(out) != set(ARMS[n]) or any(len(v) != 3 for v in out.values()):
        raise ValueError("missing arm")
    save(
        dest,
        dict(
            prediction=binding,
            scores=out,
            choices=choices,
            calls=len(pred["calls"]),
            overflows=sum(q.get("overflow", False) for q in pred["calls"]),
            seconds=pred["seconds"],
        ),
    )


def group(n, pairs):
    cases, data = zip(*pairs)
    a = {k: np.array([r["scores"][k] for r in data]) for k in ARMS[n]}
    hits = {k: v[:, :, 0] for k, v in a.items()}
    contrasts = {}
    for k in ARMS[n]:
        if k == "real":
            continue
        d = hits["real"] - hits[k]
        contrasts[k] = dict(
            paired(cases, d.mean(1)), wins=int((d > 0).sum()), losses=int((d < 0).sum())
        )
    choices = [d for r in data for d in r["choices"]]
    options = ("base", "always_patch") if n == 40 else control.OPS
    pool = np.stack([hits[k] for k in options])
    oracle = int(
        pool.sum(axis=2).max(axis=0).sum() if n == 40 else pool.max(axis=0).sum()
    )
    return dict(
        cases=len(data),
        trials=3 * len(data),
        counts={k: v.sum(axis=(0, 1)).tolist() for k, v in a.items()},
        oracle=oracle,
        decisions=len(choices),
        actions=dict(Counter(d["real"] for d in choices)),
        changes={
            k: sum(d[k] != d["real"] for d in choices)
            for k in (["text", "swapped"] if n == 40 else ["blind", "swapped", "rule"])
        },
        contrasts=contrasts,
        cost={k: sum(r[k] for r in data) for k in ("calls", "overflows", "seconds")},
    )


def report(n, m, rows):
    records = [(r["case"], load(path(n, "scores", r))) for r in rows]
    groups = {}
    for ds in ("nlco", "dcp"):
        sub = [p for p in records if p[0]["dataset"] == ds]
        groups[ds] = group(n, sub)
        active = [p for p in sub if p[1]["choices"]]
        if active:
            groups[ds + "_active"] = group(n, active)
    if len(rows) == 990:
        for ds, total in zip(["nlco", "dcp"], [(872, 29), (839, 26)][n - 40]):
            key = "base" if n == 40 else "fixed"
            if groups[ds]["counts"][key][0] != total:
                raise ValueError("baseline")
        holm([groups["nlco"]["contrasts"][k] for k in PRIMARY[n]])
    return dict(
        experiment=f"E005-1.{n}",
        cases=len(rows),
        complete=len(rows) == 990,
        manifest=digest(PLAN),
        code=m["revision"],
        metrics=["hit", "feasible", "unknown"],
        groups=groups,
    )


def main(n, limit):
    if limit not in (120, 420, 990):
        raise ValueError("wave")
    with worker_lock(root(n) / "score.lock"):
        m, rows = verify()
        rows = rows[:limit]
        if not all(path(n, "predictions", r).exists() for r in rows):
            raise ValueError("incomplete")
        h = digest(PLAN)
        with ProcessPoolExecutor(max_workers=8) as pool:
            for i, _ in enumerate(pool.map(score, ((n, r, h) for r in rows)), 1):
                if i % 100 == 0:
                    print("scored", n, i)
        result = report(n, m, rows)
        dst = root(n) / ("report.json" if limit == 990 else f"snapshot_{limit}.json")
        save(dst, result)
        print(
            n,
            limit,
            {k: result["groups"][k]["counts"] for k in ["nlco", "dcp"]},
            digest(dst),
        )


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
