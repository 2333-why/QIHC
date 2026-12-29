"""Compare step-matched replay and augmented training at each scale."""

import sys
import numpy as np
from experiments.binary_language_v1 import frozen
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from . import data as d
from .data import (
    require,
    worker_lock,
    digest,
    load,
    folder,
    blind,
    student,
    TAGS,
    replay,
)


def score(t):
    p = folder(t)
    with worker_lock(p / "score.lock"):
        rows, cs, plan = d.verify()
        cfg = d.config(t)
        h, _ = frozen.manifest(p, cfg, cs)
        expected = plan["stats"][t]
        if t != "q32":
            steps = sorted((p / "train/steps").glob("*.json"))
            order = d.order(rows, int(t[1:]))
            tokens = 0
            for j, (path, i) in enumerate(zip(steps, order, strict=True)):
                x = load(path)
                require(
                    int(path.stem) == j
                    and x["case_id"] == rows[i]["id"]
                    and x["tokens"] == len(rows[i]["ids"]) + 1
                    and x["weighted_tokens"] == 0,
                    "logged update",
                )
                tokens += x["tokens"]
            require(tokens == expected["replayed"]["target"], "labels")
        for c in cs:
            f = frozen.prediction(p, c)
            require(
                digest(f) == h[c["id"]] and 0 < load(f)["batch_size"] <= d.batch(t),
                "inference",
            )
        frozen.replay(p, cfg, cs)
        frozen.report(p, cfg, cs)


def sample(t, variant, cs):
    if variant == "repeat":
        p = folder(t)
        f = p / "report.json"
        z = load(f)
        _, key = frozen.manifest(p, d.config(t), cs)
        a = p / "decisions/frozen.json"
        require(
            load(a)["binding"] == key and z["source"] == digest(a), "frozen decisions"
        )
    elif t == "q32":
        tag = dict(augmented="fresh", sft="sft")[variant]
        f = blind.OUT / "reports" / (tag + ".json")
        expected = load(d.DOC / "E005-1.71_summary_20261229_007.json")["reports"][tag]
        require(digest(f) == expected, "32B source")
    else:
        s = int(t[1:])
        tag = dict(augmented="equal", sft="sft")[variant]
        f = student.run(s) / "reports" / (tag + ".json")
        expected = load(d.DOC / "E005-1.78_summary_20261229_001.json")["inputs"][
            str(s) + "." + tag
        ]
        require(digest(f) == expected, "4B source")
    z = load(f)
    require([r["id"] for r in z["rows"]] == [c["id"] for c in cs], "paired cohort")
    return digest(f), z["rows"]


def merge(by_tag, tags, ds, cs):
    observations = {}
    arrays = {}
    ids = [c["id"] for c in cs if c["dataset"] == ds]
    n = blind.COUNT[ds]
    require(len(ids) == len(set(ids)) == n, "ordered IDs")
    for variant in ("sft", "repeat", "augmented"):
        data = [[r for r in by_tag[t][variant] if r["dataset"] == ds] for t in tags]
        require(all([r["id"] for r in x] == ids for x in data), "paired data")
        require(
            all(
                [r["prompt"] for r in x] == [r["prompt"] for r in b]
                for x, b in zip(
                    data,
                    [
                        [r for r in by_tag[t]["augmented"] if r["dataset"] == ds]
                        for t in tags
                    ],
                    strict=True,
                )
            ),
            "paired prompt lengths",
        )
        stats = {
            k: sum(r[k] for grp in data for r in grp)
            for k in ("prompt", "tokens", "valid", "raw_match", "post_match")
        }
        x = np.hstack([np.array([r["hits"]["full"] for r in grp]) for grp in data])
        require(
            x.shape == (n, 3 * len(tags)) and np.isin(x, [0, 1]).all(), "seed lattice"
        )
        arrays[variant] = x
        stats["full_by_seed"] = x.sum(axis=0).tolist()
        flat = [r for grp in data for r in grp]
        stats.update(
            calls=len(flat),
            trials=int(x.size),
            feasible=sum(sum(r["feasible"]["full"]) for r in flat),
            hits={
                k: sum(sum(r["hits"][k]) for r in flat)
                for k in ("full", "raw", "local", "highs")
            },
            by_family={
                f: sum(sum(r["hits"]["full"]) for r in flat if r["family"] == f)
                for f in sorted(set(r["family"] for r in flat))
            },
        )
        observations[variant] = stats
    tests = {}
    if ds == "novel":
        for a, b in [("augmented", "repeat"), ("repeat", "sft")]:
            diff = arrays[a] - arrays[b]
            tests[a + "_vs_" + b] = dict(
                left=int(arrays[a].sum()),
                right=int(arrays[b].sum()),
                gains=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                **paired([dict(id=i) for i in ids], diff.mean(axis=1)),
            )
    return dict(stats=observations, tests=tests)


def summarize():
    _, cs, plan = d.verify()
    rows = {}
    hashes = {}
    for t in TAGS:
        rows[t] = {}
        for v in ("sft", "repeat", "augmented"):
            hashes[t + "." + v], rows[t][v] = sample(t, v, cs)
    result = {}
    for k, tags in [("q32", TAGS[:1]), ("q4", TAGS[1:])]:
        result[k] = {ds: merge(rows, tags, ds, cs) for ds in blind.COUNT}
    tests = [z for g in result.values() for z in g["novel"]["tests"].values()]
    require(len(tests) == 4, "test count")
    holm(tests)
    h = replay.sealed(
        d.OUT / "report.json",
        dict(plan=digest(d.LOCK), inputs=hashes, panels=result, training=plan["stats"]),
    )
    print("SUMMARY", h)
    for k, g in result.items():
        print(
            k,
            [
                (key, v["left"], v["right"], v["delta"], v["holm"])
                for key, v in g["novel"]["tests"].items()
            ],
        )


def status():
    for t in TAGS:
        p = folder(t)
        print(t, len(list((p / "train/steps").glob("*.json"))), *frozen.status(p))


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "status":
        status()
    elif action == "score":
        score(*args)
    elif action == "summarize":
        with worker_lock(d.OUT / "summary.lock"):
            summarize()
    else:
        raise ValueError(action)
