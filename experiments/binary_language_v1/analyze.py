"""Match by question. Separate Gemma, where the format failure motivated the new notation."""

import sys
import numpy as np
from experiments.blind_transfer_v1 import report as previous
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .common import (
    LANE,
    OUT,
    parent,
    inputs,
    load,
    code,
    digest,
    require,
    worker_lock,
    sealed,
    value_digest,
)
from .infer import settings
from .frozen import status, replay, report, manifest


def compare(rows, prior):
    stats = {}
    for ds, n in parent.COUNT.items():
        a = [r for r in rows if r["dataset"] == ds]
        b = [r for r in prior if r["dataset"] == ds]
        require(
            n == len(a) == len(b) and [x["id"] for x in a] == [x["id"] for x in b],
            "unpaired",
        )
        results = {}
        lhs = np.array([x["hits"]["full"] for x in a])
        for k, rhs in (("original", b), ("raw", a), ("local", a)):
            name = "full" if k == "original" else k
            post = np.array([x["hits"][name] for x in rhs])
            d = lhs - post
            z = dict(
                n=n,
                left=int(lhs.sum()),
                right=int(post.sum()),
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
            )
            if ds == "novel":
                z.update(paired(a, d.mean(1)))
            else:
                z["delta"] = float(d.mean())
            results[k] = z
        stats[ds] = results
    return stats


def summarize():
    labels = {}
    family = []
    tests = {}
    totals = {}
    for t in LANE:
        f = OUT / t / "report.json"
        base = previous.score_file(t)
        if not f.exists() or not base.exists():
            if t != "gemma":
                family.extend(dict(p=1.0) for _ in range(3))
            continue
        _, cs = inputs(t)
        _, key = manifest(OUT / t, settings(t), cs)
        choices = OUT / t / "decisions/frozen.json"
        require(load(choices)["binding"] == key, "search inputs changed")
        current = load(f)
        before = load(base)
        require(
            current["source"] == digest(choices)
            and before["bound"]["decisions"] == digest(previous.archive(t)),
            "version",
        )
        labels[t] = [digest(f), digest(base)]
        tests[t] = compare(current["rows"], before["rows"])
        totals[t] = {k: current["overview"][k] for k in parent.COUNT}
        if t != "gemma":
            family.extend(tests[t]["novel"].values())
    require(len(family) == 12, "calibration strata")
    holm(family)
    for t in tests:
        print(
            t,
            [
                (k, round(z["delta"] * 100, 2), z.get("holm"))
                for k, z in tests[t]["novel"].items()
            ],
        )
    results = dict(sources=labels, tests=tests, counts=totals, code=code("analyze"))
    f = OUT / ("summary-" + value_digest(labels)[:14] + ".json")
    print(f.name, sealed(f, results))


if __name__ == "__main__":
    cmd, *ts = sys.argv[1:]
    if cmd == "summarize":
        with worker_lock(OUT / "summary.lock"):
            summarize()
    elif cmd == "status":
        for t in LANE:
            print(t, *status(OUT / t))
    elif cmd in ("replay", "report") and ts:
        for t in ts:
            _, cs = inputs(t)
            (replay if cmd == "replay" else report)(OUT / t, settings(t), cs)
    else:
        raise ValueError(cmd)
