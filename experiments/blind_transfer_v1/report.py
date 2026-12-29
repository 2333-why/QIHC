"""Paired, problem-level analysis after locking both inference and search."""

from collections import Counter
from .common import (
    OUT,
    MAN,
    SEEDS,
    COUNT,
    CHECKPOINTS,
    LANES,
    value_digest,
    inputs,
    pred,
    code,
    decision,
    digest,
    load,
    require,
    worker_lock,
)
from .replay import archive, manifest, sealed, version
from experiments.contract_feedback_v1.projection import project
from experiments.contract_feedback_v1.report import canonical
from experiments.confirm_v1.score import bits
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
import numpy as np

ARMS = ("full", "local", "sampled", "raw", "raw_local", "displaced", "metropolis")
EXACT = ("highs", "highs_raw")
REP = OUT / "reports"
PRIMARY = [("fresh", "full", "sft", "full")] + [
    ("fresh", "full", "fresh", a) for a in ("raw", "local", "sampled")
]
TRANSFER = [
    (tag, "full", tag, a)
    for n in (72, 73, 74, 75, 76)
    for tag in LANES[n]
    for a in ("raw", "local")
]


def score_file(tag):
    return REP / (tag + ".json")


def score_one(c, prediction, record, ref):
    cid = c["id"]
    m = prediction["value"]["model"]
    y, kind = project(c["question"], m)
    require(
        kind == record["kind"] and value_digest(y) == record["model"],
        "projection changed",
    )
    require(prediction["case_id"] == cid == record["case"], "case")
    z = canonical(ref["gold"])
    match = canonical(m) == z
    post = canonical(y) == z
    hits, feasible = {}, {}
    for k in (*ARMS, *EXACT):
        arr = record["out"][k] if k in ARMS else [record["exact"][k]]
        require(len(arr) == (len(SEEDS) if k in ARMS else 1), "sample count")
        marks = [bits(ref, x) for x in arr]
        hits[k] = [b[0] for b in marks]
        feasible[k] = [b[1] for b in marks]
    if m is None:
        require(not any(sum(z) for z in feasible.values()), "invalid draft scored")
    if kind == "none":
        require(
            record["out"]["full"] == record["out"]["raw"] == record["out"]["displaced"],
            "unchanged",
        )
        require(record["out"]["local"] == record["out"]["raw_local"], "local")
    if not record["block"]:
        require(record["out"]["full"] == record["out"]["sampled"], "readout fallback")
    return dict(
        id=cid,
        dataset=c["dataset"],
        family=c["family"],
        n=len(c["variable_names"]),
        variant=c["variant"],
        valid=m is not None,
        raw_match=match,
        post_match=post,
        kind=kind,
        block=record["block"],
        raw_block=record["raw_block"],
        prompt=prediction["prompt_tokens"],
        tokens=prediction["completion_tokens"],
        cost=prediction["seconds_per_case"],
        device=prediction["device"],
        status=record["status"],
        hits=hits,
        feasible=feasible,
    )


def group(rows):
    counts = {
        a: sum(int(r[a]) for r in rows)
        for a in (
            "valid",
            "raw_match",
            "post_match",
            "block",
            "raw_block",
            "prompt",
            "tokens",
        )
    }
    counts.update(
        dict(
            n=len(rows),
            new_match=sum(not r["raw_match"] and r["post_match"] for r in rows),
            lost_match=sum(r["raw_match"] and not r["post_match"] for r in rows),
            kind=dict(Counter(r["kind"] for r in rows)),
            seconds=sum(r["cost"] for r in rows),
            device=dict(Counter(r["device"] for r in rows)),
            status={a: dict(Counter(r["status"][a] for r in rows)) for a in EXACT},
        )
    )
    for metric in ("hits", "feasible"):
        counts[metric] = {
            k: np.sum([r[metric][k] for r in rows], axis=0).tolist()
            for k in (*ARMS, *EXACT)
        }
    return counts


def overview(rows):
    result = {}
    for ds, size in COUNT.items():
        subs = [r for r in rows if r["dataset"] == ds]
        require(len(subs) == size, "cohort")
        result[ds] = group(subs)
        for field in ("family", "n", "variant", "kind"):
            for val in sorted(set(r[field] for r in subs)):
                result[f"{ds}.{field}.{val}"] = group(
                    [r for r in subs if r[field] == val]
                )
    return result


def report(tag):
    with worker_lock(REP / (tag + ".lock")):
        m, cs = inputs()
        old, h = manifest(tag, cs)
        frozen = load(archive(tag))
        key = dict(tables=h, solver=version(), seeds=list(SEEDS))
        require(
            frozen["binding"] == key and set(frozen["hashes"]) == set(old["hashes"]),
            "freeze mismatch",
        )
        bound = dict(
            manifest=digest(MAN),
            decisions=digest(archive(tag)),
            code=code(["report.py"]),
            tag=tag,
        )
        # No reference is touched before validating both complete snapshots.
        for c in cs:
            cid = c["id"]
            require(
                digest(pred(tag, c)) == old["hashes"][cid]
                and digest(decision(tag, c)) == frozen["hashes"][cid],
                "digest " + cid,
            )
        p = OUT / "references.json"
        require(m["references"] == digest(p), "reference digest")
        refs = load(p)
        require(set(refs) == set(old["hashes"]), "reference ids")
        rows = []
        for c in cs:
            cid = c["id"]
            o = load(pred(tag, c))
            v = load(decision(tag, c))
            require(
                v["binding"] == key
                and v["prediction"] == old["hashes"][cid]
                and o["settings"] == old["settings"],
                "row binding",
            )
            rows.append(score_one(c, o, v, refs[cid]))
        sha = sealed(
            score_file(tag), dict(bound=bound, rows=rows, overview=overview(rows))
        )
        print("SCORED", tag, len(rows), sha, flush=True)


def compare(a, b, arm, control, ds, metric="hits"):
    aa = [r for r in a if r["dataset"] == ds]
    bb = [r for r in b if r["dataset"] == ds]
    require(
        len(aa) == len(bb) == COUNT[ds]
        and [r["id"] for r in aa] == [r["id"] for r in bb],
        "pair order",
    )
    ta = np.asarray([r[metric][arm] for r in aa])
    tb = np.asarray([r[metric][control] for r in bb])
    require(ta.shape == tb.shape and ta.shape[1] == len(SEEDS), "seed order")
    diff = (ta - tb).mean(axis=1)
    return dict(
        **paired(aa, diff),
        n=len(aa),
        tests=ta.size,
        left=int(ta.sum()),
        right=int(tb.sum()),
        gains=int((ta > tb).sum()),
        losses=int((ta < tb).sum()),
        per_seed=(ta - tb).sum(axis=0).tolist(),
    )


def family(data, pairs):
    result = {}
    test = []
    for a, x, b, y in pairs:
        name = f"{a}.{x}-{b}.{y}"
        if a not in data or b not in data:
            result[name] = None
            test.append(dict(p=1.0))
        else:
            r = compare(data[a], data[b], x, y, "novel")
            result[name] = r
            test.append(r)
    holm(test)
    return result


def summarize():
    _, cs = inputs()
    ids = [c["id"] for c in cs]
    reports, rows, info = {}, {}, {}
    for tag in CHECKPOINTS:
        p = score_file(tag)
        if not p.exists():
            continue
        s = load(p)
        require(
            s["bound"]
            == dict(
                manifest=digest(MAN),
                decisions=digest(archive(tag)),
                code=code(["report.py"]),
                tag=tag,
            ),
            "stale report",
        )
        require([r["id"] for r in s["rows"]] == ids, "ordered cohort")
        reports[tag] = digest(p)
        rows[tag] = s["rows"]
        info[tag] = {d: s["overview"][d] for d in COUNT}
    require(bool(rows), "no reports")
    record = dict(
        reports=reports,
        pending=[k for k in CHECKPOINTS if k not in reports],
        counts=info,
        primary=family(rows, PRIMARY),
        transfer=family(rows, TRANSFER),
    )
    path = REP / ("summary-" + value_digest(reports)[:16] + ".json")
    sha = sealed(path, record)
    print("SUMMARY", path.name, sha, "pending", record["pending"])
    for tag, row in info.items():
        print(
            tag, [(ds, row[ds]["valid"], sum(row[ds]["hits"]["full"])) for ds in COUNT]
        )
    for entry in (record["primary"], record["transfer"]):
        for k, r in entry.items():
            if r:
                print(k, "pp", round(100 * r["delta"], 3), "Holm", r["holm"])
    return record
