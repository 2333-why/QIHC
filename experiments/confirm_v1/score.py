"""Scores are read only after predictions have been frozen across all shards."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
import sys
from qihc.generic.bounded import violations, objective
from qihc.experiment_runtime.storage import value_digest
from experiments.decision_audit_v1.run import summarize
from experiments.feedback_routing_v1.score import holm
from .common import OUT, MAN, run, load, save, digest, SEEDS, inputs, worker_lock
from .infer import path, read, agreement, endpoints

CONTROL = ["fixed", "cycle", "local", "rule", "blind", "swapped"]
TESTS = {
    46: ["sft", "equal"],
    47: ["compile", "text", "swapped"],
    48: CONTROL,
    49: CONTROL,
}
TAGS = {
    46: ["base", "sft", "equal", "fresh"],
    47: ["fresh", "compile", "equal", "frozen", "trained"],
    48: ["fresh", "compile", "route"],
    49: [
        "small",
        "base",
        "fresh",
        "compile",
        "equal",
        "frozen",
        "trained",
        "route",
        "joint",
    ],
}


def bits(ref, x):
    if x is None:
        return [0, 0, 0]
    m = ref["gold"]
    if (
        len(x) != len(m["variables"])
        or any(v not in (0, 1) for v in x)
        or violations(m, x).sum()
    ):
        return [0, 0, 0]
    return [int(abs(float(objective(m, x)) - ref["optimum"]) < 1e-6), 1, 0]


def one(item):
    n, b, c, ref, files = item
    out = run(n) / "scores" / (c["id"] + ".json")
    rec = {}
    for tag, h in files.items():
        if digest(path(tag, c)) != h:
            raise ValueError("decision hash")
        rec[tag] = read(tag, c, b)
    if out.exists():
        cached = load(out)
        if cached["files"] != files or cached["manifest"] != b:
            raise ValueError("score binding")
        return cached
    models = {k: v["model"] for k, v in rec.items() if "model" in v}
    memo = {}
    scores = {}

    def terminal(a, k="pt"):
        key = (value_digest(a), k)
        if key not in memo:
            memo[key] = [
                bits(ref, endpoints(a, k, c["id"], s)["repaired"] if a else None)
                for s in SEEDS
            ]
        return memo[key]

    def trajectory(tag, k):
        return [bits(ref, v.get(k, v["fixed"]) if v else None) for v in rec[tag]["out"]]

    extras = dict(initial_valid=models["fresh"] is not None)
    if n == 46:
        scores = {a: terminal(m) for a, m in models.items()}
        scores["real"] = scores.pop("fresh")
    if n in (47, 49):
        choices = agreement(rec["frozen"]["actions"], rec["trained"]["actions"])
        extras.update(
            choices=choices,
            available=rec["frozen"]["available"],
            cards=rec["frozen"]["cards"],
        )
        for k in ["fresh", "compile"]:
            scores[k] = terminal(models[k])
        for k, take in choices.items():
            models[k] = models["equal" if take else "compile"]
            scores[k] = terminal(models[k])
        if n == 47:
            scores["real"] = scores.pop("witness")
    if n in (48, 49):
        if n == 49:
            scores["feedback_swapped"] = scores.pop("swapped")
        for k in ["real", *CONTROL, "random"]:
            scores[k] = trajectory("route", k)
        if n == 49:
            scores["joint"] = trajectory("joint", "real")
            for k in ["small", "base", "fresh", "compile", "witness"]:
                for method in ["sa", "pt", "pbit"]:
                    scores[k + "_" + method] = terminal(models[k], method)
    data = dict(
        manifest=b,
        files=files,
        scores=scores,
        extra=extras,
        valid={k: m is not None for k, m in models.items()},
    )
    save(out, data)
    return data


def report(n, k):
    m, cases = inputs(n)
    b = digest(MAN)
    d = run(n)
    for i in range(k):
        v = load(d / f"worker_{i}.json")
        if v != dict(manifest=b, count=len(cases[i::k]), shards=k):
            raise ValueError("unfinished")
    files = [{tag: digest(path(tag, c)) for tag in TAGS[n]} for c in cases]
    freeze = d / "frozen.json"
    if freeze.exists() and load(freeze) != files:
        raise ValueError("changed predictions")
    save(freeze, files)
    if digest(OUT / "references.json") != m["references"]:
        raise ValueError("reference")
    refs = load(OUT / "references.json")
    records = []
    with ProcessPoolExecutor(10) as pool:
        for j, r in enumerate(
            pool.map(
                one,
                [
                    (n, b, c, refs[c["id"]], f)
                    for c, f in zip(cases, files, strict=True)
                ],
                chunksize=3,
            ),
            1,
        ):
            records.append(r)
            if j % 50 == 0:
                print("SCORE", j)
    write_report(n, m, cases, records)


def group_scores(n, cases, records):
    groups = defaultdict(list)
    for c, r in zip(cases, records, strict=True):
        ds = c["dataset"]
        keys = [ds, ds + "_" + c["family"], ds + "_" + c["stage"]]
        if n == 47:
            keys.append(ds + ("_valid" if r["extra"]["initial_valid"] else "_invalid"))
        if c["family"] != "KP":
            keys.append(ds + "_nonKP")
        for label in keys:
            groups[label].append((c, r))
    summaries = {}
    for label, pairs in groups.items():
        cc, rr = zip(*pairs)
        g = summarize(n, cc, [r["scores"] for r in rr])
        if label == "confirm" and n in (46, 48):
            holm([g["contrasts"][x] for x in TESTS[n]])
        if n == 49:
            from experiments.paper_v1.score import paired
            import numpy as np

            g["extra_contrasts"] = {}
            for left, right in [
                ("joint", "fixed"),
                ("joint", "real"),
                ("base_pt", "small_pt"),
                ("fresh_pt", "base_pt"),
                ("witness_pt", "compile_pt"),
            ]:
                diff = np.array(
                    [
                        [
                            a[0] - b[0]
                            for a, b in zip(r["scores"][left], r["scores"][right])
                        ]
                        for r in rr
                    ]
                )
                g["extra_contrasts"][left + "-" + right] = paired(cc, diff.mean(1))
        g["valid"] = dict(Counter(k for r in rr for k, v in r["valid"].items() if v))
        summaries[label] = g
    return summaries


def write_report(n, m, cases, records, **metadata):
    d = run(n)
    summaries = group_scores(n, cases, records)
    save(
        d / "report.json",
        dict(
            experiment=f"E005-1.{n}",
            code=m["revision"],
            manifest=digest(MAN),
            files=digest(d / "frozen.json"),
            cases=len(cases),
            groups=summaries,
            metrics=["hit", "feasible", "unknown"],
            **metadata,
        ),
    )
    print("COMPLETE", n, digest(d / "report.json"))


if __name__ == "__main__":
    n, k = map(int, sys.argv[1:])
    with worker_lock(run(n) / "score.lock"):
        report(n, k)
