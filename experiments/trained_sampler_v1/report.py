"""Recombine precomputed equal-budget endpoints after the policy choices are frozen."""

import json
from experiments.pbit_dual_v1.report import paired
from qihc.experiment_runtime.storage import digest, load, save
from .data import ARMS, METHODS, ROLES, RUN


def report():
    missing = [r for r in ROLES if not (RUN / f"done_{r}.json").exists()]
    if missing:
        print("Pending GPU workers:", missing, flush=True)
        return False
    m = load(RUN / "manifest.json")
    for n, h in m["files"].items():
        if digest(RUN / n) != h:
            raise ValueError(f"Changed {n}")
    queries = load(RUN / "queries.json")
    outcomes = load(RUN / "outcomes.json")
    cases = load(RUN / "cases.json")
    validation = load(RUN / "validation.json")
    probs = {}
    validation_stats = {}
    for role in ROLES:
        for name in ("trained",) if role == "pooled" else ("trained", "frozen"):
            p = {}
            for f in sorted((RUN / "predictions" / role / name).glob("*.json")):
                p.update(load(f))
            probs[role, name] = p
            rows = [r for r in validation if role == "pooled" or r["method"] == role]
            validation_stats[f"{role}/{name}"] = dict(
                count=len(rows),
                correct=sum(
                    int((p[r["prompt"]] or 0) >= 0.5) == r["label"] for r in rows
                ),
            )
    groups = {}
    for group in ("nlco780", "dcp210", "dcp159"):
        subset = [
            c
            for c in cases
            if (
                c["dataset"] == "nlco"
                if group == "nlco780"
                else c["dataset"] == "dcp" and (group == "dcp210" or c["main"])
            )
        ]
        groups[group] = {}
        for arm in ARMS:
            for method in METHODS:
                items = []
                for c in subset:
                    rs = {
                        n: {}
                        for n in ("raw", "repair", "frozen", "specialist", "pooled")
                    }
                    for s in (17,) if c["dataset"] == "nlco" else (17, 29, 43):
                        key = json.dumps(
                            [c["dataset"], c["id"], arm, method, s],
                            separators=(",", ":"),
                        )
                        q = queries[key]
                        choices = dict(raw=0, repair=1)
                        for n, k in (
                            ("frozen", (method, "frozen")),
                            ("specialist", (method, "trained")),
                            ("pooled", ("pooled", "trained")),
                        ):
                            prob = probs[k][q] if q is not None else None
                            choices[n] = int(prob is not None and prob >= 0.5)
                        for n, a in choices.items():
                            rs[n][s] = dict(
                                outcomes[key][a], local_action=a if q is not None else 0
                            )
                    items.append((c, rs))
                stats = {}
                for n in items[0][1]:
                    primary = [rs[n][17] for c, rs in items]
                    allrows = [r for c, rs in items for r in rs[n].values()]
                    stats[n] = {
                        k: sum(bool(r.get(k)) for r in primary)
                        for k in ("hit", "feasible", "valid", "local_action", "unknown")
                    }
                    stats[n].update(
                        repeat_hits=sum(r["hit"] for r in allrows),
                        repeat_total=len(allrows),
                    )
                comparisons = {
                    f"{a}-{b}": paired(items, a, b)
                    for a in ("pooled", "specialist")
                    for b in ("raw", "repair", "frozen")
                }
                groups[group][arm + "/" + method] = dict(
                    policies=stats, paired=comparisons
                )
    save(
        RUN / "report.json",
        dict(
            experiment="E005-1.24",
            complete=True,
            code=m["code"],
            cases=len(cases),
            train=m["train"],
            validation=validation_stats,
            groups=groups,
        ),
    )
    print("COMPLETE", RUN / "report.json", flush=True)
    return True
