"""Test the complete graph cohorts. Search under each policy is sealed first."""

from collections import Counter
import sys
import numpy as np
from experiments.blind_transfer_v1.replay import sealed
from experiments.contract_feedback_v1.report import canonical
from experiments.confirm_v1.score import bits
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .common import (
    LANE,
    OUT,
    COUNT,
    code,
    digest,
    folder,
    file,
    inputs,
    load,
    require,
    value_digest,
    worker_lock,
)
from .vote import project
from .replay import prediction, replay

ARMS = (
    "full",
    "local",
    "raw",
    "raw_local",
    "sampled",
    "metropolis",
    "displaced",
    "overlap",
)
EXACT = ("highs", "highs_raw")
TASKS = {
    "186": [("fresh", "sft", "full")]
    + [("fresh", "fresh", a) for a in ("raw", "local", "sampled")],
    "187": [(t, t, a) for t in ("gemma", "qwen25") for a in ("raw", "local")],
    "188": [(t, t, "overlap") for t in LANE],
}


def path(t):
    return OUT / "reports" / (t + ".json")


def status():
    for k in LANE:
        a = []
        for mode in ("predictions", "decisions"):
            p = folder(k, mode)
            a.append(
                str(len(list(p.glob("r[0-9]*.json"))))
                + ("*" if (p / "frozen.json").exists() else "")
            )
        print(k, *a, "scored" if path(k).is_file() else "-")


def mark(c, r, z, ref):
    m = r["value"]["model"]
    post, overlap, kind, proof = project(c["question"], m)
    require(
        z["kind"] == kind
        and z["proof"] == proof
        and z["model"] == value_digest(post)
        and z["overlap"] == value_digest(overlap),
        "projection drift",
    )
    gold = canonical(ref["gold"])
    hits = {}
    feasible = {}
    for a in (*ARMS, *EXACT):
        xs = z["out"][a] if a in ARMS else [z["exact"][a]]
        require(len(xs) == (3 if a in ARMS else 1), "run count")
        scores = [bits(ref, x) for x in xs]
        hits[a] = [s[0] for s in scores]
        feasible[a] = [s[1] for s in scores]
    if m is None:
        require(not sum(map(sum, feasible.values())), "invalid model")
    if kind == "none":
        require(
            z["out"]["raw"] == z["out"]["full"] == z["out"]["displaced"], "unchanged"
        )
    if not z["block"]:
        require(z["out"]["sampled"] == z["out"]["full"], "fallback")
    return dict(
        id=c["id"],
        family=c["family"],
        n=len(c["variable_names"]),
        valid=m is not None,
        raw_match=canonical(m) == gold,
        post_match=canonical(post) == gold,
        overlap_match=canonical(overlap) == gold,
        kind=kind,
        block=z["block"],
        proof=proof,
        hits=hits,
        feasible=feasible,
        status=z["status"],
        tokens=r["completion_tokens"],
        prompt=r["prompt_tokens"],
        cost=r["seconds_per_case"],
    )


def overview(rows):
    info = {
        k: sum(int(r[k]) for r in rows)
        for k in (
            "raw_match",
            "post_match",
            "overlap_match",
            "valid",
            "block",
            "tokens",
            "prompt",
        )
    }
    info.update(
        n=len(rows),
        new_match=sum(r["post_match"] and not r["raw_match"] for r in rows),
        lost_match=sum(r["raw_match"] and not r["post_match"] for r in rows),
        kind=dict(Counter(r["kind"] for r in rows)),
        status={k: dict(Counter(r["status"][k] for r in rows)) for k in EXACT},
        seconds=sum(r["cost"] for r in rows),
    )
    for a in ("hits", "feasible"):
        info[a] = {
            k: np.sum([r[a][k] for r in rows], axis=0).tolist() for k in (*ARMS, *EXACT)
        }
    return info


def report(tag):
    m, cs = inputs()
    r, b = prediction(tag, cs)
    f = folder(tag, "decisions") / "frozen.json"
    lock = load(f)
    require(
        lock["binding"] == b and set(lock["hashes"]) == set(r["hashes"]), "wrong freeze"
    )
    rows = []
    for c in cs:
        cid = c["id"]
        p = file(tag, c)
        h = r["hashes"][cid]
        d = file(tag, c, "decisions")
        require(digest(p) == h and digest(d) == lock["hashes"][cid], "row hash")
        z = load(d)
        require(z["meta"] == dict(id=cid, parent=h, binding=b), "chain")
        rows.append((c, load(p), z))
    ref = OUT / "references.json"
    require(digest(ref) == m["references"], "references")
    truth = load(ref)
    marks = [mark(c, p, z, truth[c["id"]]) for c, p, z in rows]
    require(Counter(r["family"] for r in marks) == COUNT, "task strata")
    per = {k: overview([r for r in marks if r["family"] == k]) for k in COUNT}
    overall = overview(marks)
    out = dict(
        parent=digest(f), code=code("analyze"), rows=marks, by_task=per, overall=overall
    )
    print("REPORT", tag, sealed(path(tag), out), overall["valid"], overall["hits"])


def summarize():
    _, cs = inputs()
    sources = {}
    rows = {}
    for k in LANE:
        if not path(k).is_file():
            continue
        old = load(path(k))
        require(
            old["code"] == code("analyze")
            and old["parent"] == digest(folder(k, "decisions") / "frozen.json"),
            "report version",
        )
        require([r["id"] for r in old["rows"]] == [c["id"] for c in cs], "paired IDs")
        sources[k] = digest(path(k))
        rows[k] = old["rows"]
    tests = {}
    for name, sets in TASKS.items():
        family = []
        done = {}
        for left, right, arm in sets:
            if left not in rows or right not in rows:
                family.append(dict(p=1.0))
                continue
            x = np.asarray([r["hits"]["full"] for r in rows[left]])
            y = np.asarray([r["hits"][arm] for r in rows[right]])
            z = paired(cs, (x - y).mean(1))
            z.update(wins=int((x > y).sum()), losses=int((x < y).sum()))
            family.append(z)
            done[left + "-" + right + "-" + arm] = z
        holm(family)
        tests[name] = done
    out = dict(sources=sources, tests=tests)
    f = OUT / ("summary-" + value_digest(sources)[:12] + ".json")
    print(f.name, sealed(f, out))
    for k, v in tests.items():
        print(
            k,
            *[
                (t, round(r["delta"] * 100, 3), round(r["holm"], 5))
                for t, r in v.items()
            ],
        )


if __name__ == "__main__":
    mode, *tags = sys.argv[1:]
    require(all(t in LANE for t in tags), "tag")
    if mode == "status":
        status()
    elif mode == "summarize":
        with worker_lock(OUT / "summary.lock"):
            summarize()
    elif mode in ("replay", "report") and tags:
        for t in tags:
            if mode == "replay":
                replay(t)
            else:
                with worker_lock(path(t).with_suffix(".lock")):
                    report(t)
    else:
        raise ValueError(mode)
