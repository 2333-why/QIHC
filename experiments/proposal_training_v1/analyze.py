"""Paired contrasts across three training seeds, nested search and held-out questions."""

import sys
import numpy as np
from experiments.blind_training_v1 import analyze as baseline
from experiments.binary_language_v1 import frozen
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .data import (
    OUT,
    ARMS,
    LOCK,
    SEEDS,
    config,
    digest,
    load,
    verify,
    sealed,
    blind,
    folder,
    require,
)

CONTROLS = ("visited", "sft", "equal", "guided")


def read(s, a, cs):
    if a in ARMS:
        p = folder(s, a)
        f = p / "report.json"
        r = load(f)
        _, key = frozen.manifest(p, config(s, a), cs)
        d = p / "decisions/frozen.json"
        require(r["source"] == digest(d) and load(d)["binding"] == key, "source")
    else:
        f = baseline.report_path(s, a)
        r = load(f)
        require(
            r["decisions"] == digest(baseline.destination(s, a) / "frozen.json")
            and r["manifest"] == digest(blind.MAN)
            and r["seed"] == s
            and r["arm"] == a,
            "baseline",
        )
    require(
        r["code"] == blind.code(["report.py"])
        and [(v["id"], v["dataset"]) for v in r["rows"]]
        == [(c["id"], c["dataset"]) for c in cs],
        "paired rows",
    )
    return digest(f), r


def contrasts(data, ds):
    ids = None
    hits = {}
    for a in ("proposal", *CONTROLS):
        by_seed = []
        for s in SEEDS:
            rows = [r for r in data[s, a] if r["dataset"] == ds]
            names = [r["id"] for r in rows]
            if ids is None:
                ids = names
            require(names == ids and len(set(ids)) == blind.COUNT[ds], "paired IDs")
            by_seed.append([r["hits"]["full"] for r in rows])
        v = np.asarray(by_seed, dtype=np.int64)
        require(
            v.shape == (len(SEEDS), len(ids), len(blind.SEEDS))
            and np.all((v == 0) | (v == 1)),
            "hit matrix",
        )
        hits[a] = v
    tests = {}
    for a in CONTROLS:
        left, right = hits["proposal"], hits[a]
        d = left - right
        t = dict(
            n=len(ids),
            attempts=d.size,
            left=int(left.sum()),
            right=int(right.sum()),
            gain=int((d > 0).sum()),
            loss=int((d < 0).sum()),
            delta_by_seed=d.mean((1, 2)).tolist(),
            delta=float(d.mean()),
        )
        if ds == "novel":
            t.update(paired([dict(id=cid) for cid in ids], d.mean((0, 2))))
        tests[a] = t
    if ds == "novel":
        holm(list(tests.values()))
    return tests


def summarize():
    _, cs, _ = verify()
    sources = {}
    by_arm = {}
    rows = {}
    for s in SEEDS:
        for a in ("proposal", *CONTROLS):
            h, r = read(s, a, cs)
            sources[f"{s}.{a}"] = h
            by_arm[f"{s}.{a}"] = r["overview"]
            rows[s, a] = r["rows"]
    tests = {ds: contrasts(rows, ds) for ds in blind.COUNT}
    sha = sealed(
        OUT / "summary.json",
        dict(manifest=digest(LOCK), inputs=sources, counts=by_arm, tests=tests),
    )
    print("SUMMARY", sha)
    for ds, results in tests.items():
        for a, k in results.items():
            print(
                ds,
                a,
                k["left"],
                k["right"],
                round(k["delta"] * 100, 3),
                k.get("holm", "-"),
            )


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        for s in SEEDS:
            for a in ARMS:
                p = folder(s, a)
                print(
                    s,
                    a,
                    len(list((p / "train/steps").glob("*.json"))),
                    *frozen.status(p),
                )
    elif cmd == "summarize":
        summarize()
    else:
        require(cmd in {"replay", "report"}, "action")
        s = int(sys.argv[2])
        _, cs, _ = verify()
        for a in sys.argv[3:] or ARMS:
            p = folder(s, a)
            (frozen.replay if cmd == "replay" else frozen.report)(p, config(s, a), cs)
