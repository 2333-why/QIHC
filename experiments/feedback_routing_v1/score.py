"""Read reference labels only after saving all decisions. Match outcomes to prior controls."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments.paper_v1.score import evaluate_one, inputs, parent, paired
from .study import OUT, PLAN, verify, old, SEEDS, digest, load, save, path, worker_lock
from .policy import MENU, portfolio

F = ("base", "frozen_text", "frozen", "text", "swapped", "witness")
S = (
    "fixed",
    "continue",
    "restart",
    "expand",
    "split",
    "rule",
    "random",
    "shuffled",
    "llm",
)


def score(item):
    row, active, manifest = item
    c = row["case"]
    out = path("scores", row)
    files = {
        k: path(k, row) for k in (["feedback", "route"] if active else ["feedback"])
    }
    binding = {k: digest(v) for k, v in files.items()}
    if out.exists():
        if load(out)["binding"] != binding:
            raise ValueError("stale decisions")
        return
    pred = {k: load(v) for k, v in files.items()}
    if any(v["manifest"] != manifest for v in pred.values()):
        raise ValueError("manifest")
    prior = load(old.path("scores", c))
    priorfile = old.path("predictions", c)
    if (
        prior["prediction"] != digest(priorfile)
        or load(priorfile)["manifest"] != old_manifest()
    ):
        raise ValueError("prior")
    prev = prior["scores"]
    ip = parent.file("inputs", c)
    if digest(ip) != inputs()[str(ip.relative_to(parent.RUN))]:
        raise ValueError("reference")
    ref = load(ip)["reference"]
    a = pred["feedback"]["result"]["actions"]
    scores = dict(base=prev["base"], frozen_text=prev["text"], frozen=prev["witness"])
    for k, v in a.items():
        scores[k] = prev["alternate" if v else "base"]
    arms = S if active else MENU
    scores.update({k: [] for k in arms})
    memo = {}

    def bits(x):
        y = tuple(x)
        if y not in memo:
            z = evaluate_one(c, ref, dict(x=x, status="evaluated"))
            memo[y] = [
                int(z["hit"]),
                int(z["feasible"]),
                int(z.get("status") == "reference_unknown"),
            ]
        return memo[y]

    actions = []
    for i, s in enumerate(SEEDS):
        if row["a"] is None:
            for k in arms:
                scores[k].append([0, 0, 0])
            continue
        xs = portfolio(row["a"], row["ends"][str(s)], c["id"], s)
        values = {k: bits(x) for k, x in xs.items()}
        if values["fixed"] != prev["fixed"][i] or values["continue"] != prev["raw"][i]:
            raise ValueError("replay mismatch")
        if active:
            d = pred["route"]["result"][str(s)]["choices"]
            actions.append(d["llm"])
            values.update({k: values[v] for k, v in d.items()})
        for k in arms:
            scores[k].append(values[k])
    save(
        out,
        dict(
            binding=binding,
            scores=scores,
            actions=actions,
            switch=a,
            probed=bool(row["questions"]),
            cost={
                k: [
                    len(v["calls"]),
                    sum(x.get("overflow", False) for x in v["calls"]),
                    v["seconds"],
                ]
                for k, v in pred.items()
            },
        ),
    )


from functools import lru_cache


@lru_cache(None)
def old_manifest():
    return digest(old.PLAN)


def group(rows, n, active):
    cases, data = zip(*rows)
    if n == 38:
        arms, focus, controls = F, "witness", ["base", "frozen", "text", "swapped"]
    else:
        arms, focus, controls = (
            (S, "llm", ["fixed", "rule", "random", "shuffled"])
            if active
            else (MENU, "fixed", [])
        )
    v = {k: np.array([r["scores"][k] for r in data]) for k in arms}
    hits = {k: a[:, :, 0] for k, a in v.items()}
    contrasts = {}
    for k in controls:
        d = hits[focus] - hits[k]
        contrasts[k] = dict(
            paired(cases, d.mean(1)), different=int(np.count_nonzero(d))
        )
    cost = "feedback" if n == 38 else "route"
    extra = (
        dict(
            switches={
                k: sum(r["switch"][k] for r in data)
                for k in ("witness", "text", "swapped")
            },
            probed=sum(r["probed"] for r in data),
        )
        if n == 38
        else dict(
            choices=dict(Counter(x for r in data for x in r["actions"])),
            union=int(np.maximum.reduce([hits[k] for k in MENU]).sum()),
        )
    )
    return dict(
        cases=len(data),
        trials=3 * len(data),
        focus=focus,
        contrasts=contrasts,
        counts={k: x.sum(axis=(0, 1)).tolist() for k, x in v.items()},
        calls_overflows_seconds=np.sum(
            [r["cost"].get(cost, [0, 0, 0]) for r in data], axis=0
        ).tolist(),
        **extra,
    )


def holm(family):
    high = 0.0
    for i, r in enumerate(sorted(family, key=lambda t: t["p"])):
        high = max(high, min(1.0, r["p"] * (len(family) - i)))
        r["holm"] = high


def report(rows, m, active):
    data = [(r["case"], load(path("scores", r))) for r in rows]
    results = {}
    family = []
    for n in (38, 39):
        groups = {}
        for ds in ("nlco", "dcp"):
            sub = [v for v in data if v[0]["dataset"] == ds]
            groups[ds] = group(sub, n, active)
            if n == 38:
                yes = [v for v in sub if v[1]["probed"]]
                if yes:
                    groups[ds + "_probed"] = group(yes, n, active)
        family.extend(groups["nlco"]["contrasts"].values())
        results[n] = groups
    holm(family)
    return results


def main():
    with worker_lock(OUT / "score.lock"):
        m, rows = verify()
        active = m["screen"]["passed"]
        h = digest(PLAN)
        for k in ["feedback"] + (["route"] if active else []):
            if not all(path(k, r).exists() for r in rows):
                raise ValueError("incomplete")
        with ProcessPoolExecutor(max_workers=8) as pool:
            for i, _ in enumerate(pool.map(score, ((r, active, h) for r in rows)), 1):
                if i % 100 == 0:
                    print("scored", i)
        results = report(rows, m, active)
        for n, g in results.items():
            for ds, expected in [
                ("nlco", (872, 868, 839, 794)),
                ("dcp", (29, 37, 26, 27)),
            ]:
                if (
                    tuple(
                        results[idx][ds]["counts"][arm][0]
                        for idx, arm in [
                            (38, "base"),
                            (38, "frozen"),
                            (39, "fixed"),
                            (39, "continue"),
                        ]
                    )
                    != expected
                ):
                    raise ValueError("prior changed")
            save(
                OUT / f"E005-1.{n}/report.json",
                dict(
                    experiment=f"E005-1.{n}",
                    manifest=h,
                    code=m["revision"],
                    cases=len(rows),
                    metrics=["hit", "feasible", "unknown"],
                    groups=g,
                    screen=m["screen"],
                    router_active=active,
                    training=load(OUT / "training.json") if n == 38 else None,
                ),
            )
            print(n, {k: v["counts"] for k, v in g.items()})


if __name__ == "__main__":
    main()
