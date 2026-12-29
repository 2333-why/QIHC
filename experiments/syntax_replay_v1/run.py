"""Replay only corrections that pass the unchanged parser, on a new result tree."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import sys

from experiments.blind_transfer_v1 import common as old
from experiments.blind_transfer_v1 import replay as policy
from experiments.blind_transfer_v1.infer import parse
from experiments.blind_transfer_v1.report import score_one, score_file, overview
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    worker_lock,
    value_digest,
)
from experiments.contract_feedback_v1.archive import require
from .syntax import fix

HERE = Path(__file__).resolve().parent
OUT = old.BASE / "results/E005-1.94_syntax"


def inputs(t):
    m, cs = old.inputs()
    token, h = policy.manifest(t, cs)
    f = policy.archive(t)
    locked = load(f)
    require(
        locked["binding"]
        == dict(tables=h, solver=policy.version(), seeds=list(old.SEEDS)),
        "decision settings",
    )
    require(score_file(t).is_file(), "score parent first")
    key = dict(
        source=digest(f),
        report=digest(score_file(t)),
        syntax=digest(HERE / "syntax.py"),
        driver=digest(HERE / "run.py"),
        parser=old.code(["infer.py"]),
    )
    return m, cs, token["hashes"], locked["hashes"], key


def path(t, c):
    return OUT / t / "entries" / (c["id"] + ".json")


def one(task):
    t, c, h, k, rev = task
    f = path(t, c)
    p = old.pred(t, c)
    d = old.decision(t, c)
    require(digest(p) == h and digest(d) == k, "parent changed")
    meta = dict(id=c["id"], label=t, pred=h, decision=k, key=rev)
    if f.is_file():
        require(load(f)["meta"] == meta, "resume")
    else:
        z = load(p)
        require(z["case_id"] == c["id"] and load(d)["prediction"] == h, "case")
        v = z["value"]
        text = fix(v["raw"], c["variable_names"]) if v["model"] is None else None
        r = parse(c, text) if text is not None else None
        y = policy.choose(c, r["model"]) if r and r["model"] is not None else None
        save(
            f,
            dict(
                meta=meta,
                hit=text is not None,
                model=r["model"] if y else None,
                search=y,
            ),
        )
    return digest(f)


def replay(t):
    _, cs, a, b, key = inputs(t)
    items = ((t, c, a[c["id"]], b[c["id"]], value_digest(key)) for c in cs)
    with ProcessPoolExecutor(6) as pool:
        ids = {}
        for i, (c, h) in enumerate(
            zip(cs, pool.map(one, items, chunksize=2), strict=True), 1
        ):
            ids[c["id"]] = h
            if i % 100 == 0:
                print("DECISIONS", t, i, flush=True)
    print(
        "SEALED", t, policy.sealed(OUT / t / "frozen.json", dict(key=key, hashes=ids))
    )


def report(t):
    m, cs, a, b, key = inputs(t)
    f = OUT / t / "frozen.json"
    z = load(f)
    require(z["key"] == key and set(z["hashes"]) == set(a) == set(b), "bindings")
    new = []
    for c in cs:
        cid = c["id"]
        p = path(t, c)
        require(
            digest(p) == z["hashes"][cid]
            and digest(old.pred(t, c)) == a[cid]
            and digest(old.decision(t, c)) == b[cid],
            "row hash",
        )
        item = load(p)
        require(
            item["meta"]
            == dict(
                id=cid, label=t, pred=a[cid], decision=b[cid], key=value_digest(key)
            ),
            "pair",
        )
        new.append(item)
    previous = load(score_file(t))
    ref = old.OUT / "references.json"
    require(
        digest(ref) == m["references"]
        and previous["bound"]["decisions"] == key["source"],
        "reference version",
    )
    gold = load(ref)
    rows = []
    count = Counter()
    for c, u, x in zip(cs, new, previous["rows"], strict=True):
        require(c["id"] == x["id"], "order")
        if u["hit"]:
            count["syntax"] += 1
        if u["model"] is None:
            rows.append(x)
            continue
        count["reparse"] += 1
        require(not x["valid"], "replaced good draft")
        p = load(old.pred(t, c))
        p["value"]["model"] = u["model"]
        row = score_one(c, p, dict(case=c["id"], **u["search"]), gold[c["id"]])
        rows.append(row)
    stats = overview(rows)
    summary = {
        ds: dict(before=previous["overview"][ds], after=stats[ds]) for ds in old.COUNT
    }
    output = dict(counts=dict(count), source=digest(f), stats=summary)
    policy.sealed(OUT / t / "scores.json", dict(rows=rows, source=digest(f)))
    print("SUMMARY", t, dict(count), policy.sealed(OUT / t / "report.json", output))
    for ds, values in summary.items():
        for k, v in values.items():
            print(
                ds,
                k,
                v["valid"],
                v["post_match"],
                [sum(v["hits"][a]) for a in ("full", "raw", "local")],
            )


if __name__ == "__main__":
    cmd, *tags = sys.argv[1:]
    for t in tags:
        require(t in old.CHECKPOINTS, "label")
        with worker_lock(OUT / t / "worker.lock"):
            if cmd == "replay":
                replay(t)
            elif cmd == "report":
                report(t)
            else:
                raise ValueError(cmd)
