"""Pair a single deterministic assignment with each question's search success rate."""

import sys
import numpy as np

from experiments.blind_transfer_v1 import common as src
from experiments.confirm_v1.score import bits
from experiments.blind_transfer_v1.replay import sealed
from experiments.blind_transfer_v1.report import score_file
from experiments.binary_language_v1.frozen import prediction, manifest
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .direct import (
    OUT,
    EXPECTED,
    LANES,
    cfg,
    parse,
    inputs,
    load,
    require,
    digest,
    value_digest,
    MAN,
)


def aggregate(rows):
    return dict(
        n=len(rows),
        valid=sum(r["valid"] for r in rows),
        feasible=sum(r["feasible"] for r in rows),
        hits=sum(r["hit"] for r in rows),
        tokens=sum(r["tokens"] for r in rows),
        prompt=sum(r["prompt"] for r in rows),
        median_tokens=float(np.median([r["tokens"] for r in rows])),
        elapsed=sum(r["elapsed"] for r in rows),
        median_ms=float(np.median([r["elapsed"] for r in rows]) * 1000),
    )


def report(t):
    require(digest(MAN) == EXPECTED and t in LANES, "study")
    m, cs = inputs()
    p = OUT / t
    hashes, _ = manifest(p, cfg(t), cs)
    for c in cs:
        require(digest(prediction(p, c)) == hashes[c["id"]], "prediction hash")
    f = src.OUT / "references.json"
    require(digest(f) == m["references"], "reference")
    refs = load(f)
    out = []
    for c in cs:
        v = load(prediction(p, c))
        z = v["value"]
        require(
            v["case_id"] == c["id"]
            and v["settings"] == cfg(t)
            and z == parse(c, z["raw"]),
            "assignment",
        )
        hit, feasible, _ = bits(refs[c["id"]], z["x"])
        out.append(
            dict(
                id=c["id"],
                dataset=c["dataset"],
                family=c["family"],
                valid=int(z["x"] is not None),
                feasible=feasible,
                hit=hit,
                elapsed=v["seconds_per_case"],
                tokens=v["completion_tokens"],
                prompt=v["prompt_tokens"],
            )
        )
    counts = {}
    for ds, n in src.COUNT.items():
        rows = [r for r in out if r["dataset"] == ds]
        require(len(rows) == n, "size")
        counts[ds] = aggregate(rows)
        for family in sorted(set(r["family"] for r in rows)):
            counts[ds + "." + family] = aggregate(
                [r for r in rows if r["family"] == family]
            )
    sha = sealed(
        p / "report.json",
        dict(
            tag=t, source=digest(p / "predictions/frozen.json"), counts=counts, rows=out
        ),
    )
    print(t, sha, counts["novel"])


def comparison(rows, baseline):
    require([r["id"] for r in rows] == [r["id"] for r in baseline], "aligned ids")
    left = np.asarray([r["hits"]["full"] for r in rows]).mean(1)
    right = np.asarray([r["hit"] for r in baseline])
    return dict(
        **paired(rows, left - right),
        n=len(rows),
        left_trials=3 * len(rows),
        left_hits=sum(sum(r["hits"]["full"]) for r in rows),
        right_trials=len(rows),
        right_hits=int(right.sum()),
    )


def summarize():
    p = score_file("fresh")
    main = load(p)
    require(
        main["bound"]["manifest"] == EXPECTED and main["bound"]["tag"] == "fresh",
        "original main study",
    )
    ref = [r for r in main["rows"] if r["dataset"] == "novel"]
    require(
        len(ref) == 432 and sum(sum(r["hits"]["full"]) for r in ref) == 1056, "locked"
    )
    tests, files, counts, family = {}, {}, {}, []
    for t in LANES:
        q = OUT / t / "report.json"
        if q.exists():
            z = load(q)
            require(
                z["tag"] == t
                and z["source"] == digest(q.parent / "predictions/frozen.json"),
                "direct archive",
            )
            files[t] = digest(q)
            counts[t] = z["counts"]
            s = comparison(ref, [r for r in z["rows"] if r["dataset"] == "novel"])
            tests[t] = s
            family.append(s)
        else:
            family.append(dict(p=1.0))
    require(files, "at least one complete tag")
    holm(family)
    ss = OUT / ("summary-" + value_digest(files)[:16] + ".json")
    result = dict(
        main=digest(p),
        inputs=files,
        counts=counts,
        tests=tests,
        pending=sorted(set(LANES) - set(files)),
    )
    print("SUMMARY", ss.name, sealed(ss, result), result["pending"])


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "report":
        for label in sys.argv[2:]:
            report(label)
    elif action == "summarize":
        summarize()
    elif action == "status":
        for label in LANES:
            p = OUT / label
            print(
                label,
                len(list((p / "predictions").glob("[ni]*.json"))),
                (p / "predictions/frozen.json").is_file(),
                (p / "report.json").is_file(),
            )
    else:
        raise ValueError(action)
