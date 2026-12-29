"""Replay decisions before reference evaluation. Record the parent under each output."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import os
from experiments.readout_cost_v1 import run as history
from experiments.msrc_cover_v1 import run as image
from experiments.blind_transfer_v1 import common as blind
from experiments.blind_transfer_v1 import replay as frozen
from experiments.contract_feedback_v1.projection import project
from qihc.experiment_runtime.storage import (
    load,
    save,
    digest,
    value_digest,
    worker_lock,
)
from experiments.contract_feedback_v1.archive import require
from .envelope import solve, envelope, eligible

BASE = Path(os.environ.get("QIHC_NEXT", history.BASE))
OUT = BASE / "results/E005-1.81_orders"
HERE = Path(__file__).resolve().parent
IMG = "5e7b6ad5631c8dcd6aff21a0433d962136226a91cc97a968e05c78b53ae44763"


def bind(which):
    z = dict(code={k: digest(HERE / k) for k in ("envelope.py", "run.py")}, which=which)
    if which == "history":
        f = history.BEFORE / "frozen.json"
        require(
            digest(f) == history.PIN and digest(image.OUT / "frozen.json") == IMG,
            "parents",
        )
        return dict(**z, parent=history.PIN, image=IMG)
    require(which == "blind", "subset")
    _, cs = blind.inputs()
    _, h = frozen.manifest("fresh", cs)
    p = frozen.archive("fresh")
    require(
        load(p)["binding"]
        == dict(tables=h, solver=frozen.version(), seeds=list(blind.SEEDS)),
        "search parent",
    )
    return dict(**z, parent=digest(p), inputs=digest(blind.MAN))


def path(which, cid):
    return OUT / which / "decisions" / (cid + ".json")


def historical():
    pin = load(history.BEFORE / "frozen.json")["hashes"]
    old = history.OUT / "frozen.json"
    check = load(old)["hashes"] if old.exists() else None
    for i, (c, b, h) in enumerate(
        zip(history.rows(), history.bindings(), pin, strict=True)
    ):
        group = "public" if c["dataset"] == "nlco" else history.split(i, c)
        if group in history.EXPECTED:
            yield group, c, h, b, check.get(c["id"]) if check else None
    for c, h in zip(
        image.cases(), load(image.OUT / "frozen.json")["hashes"], strict=True
    ):
        yield "msrc", c, h, None, None


def prospective():
    f = load(frozen.archive("fresh"))
    _, cs = blind.inputs()
    for c in cs:
        yield c["dataset"], c, f["hashes"][c["id"]], None, None


def old(c, b, h, pre):
    cid = c["id"]
    m = history.models(c, b)["fresh_post"]
    if eligible(m) is None:
        return None
    f = history.previous(c)
    require(digest(f) == h, "old policy")
    rec = load(f)["out"]
    if pre:
        require(digest(history.dest(c)) == pre, "cost entry")
        checks = load(history.dest(c))["trials"]
    trials = []
    for j, s in enumerate(history.SEEDS):
        r = solve(
            m, cid, s, dict(conditional=rec["fresh_post"][j], sampled=rec["sampled"][j])
        )
        if pre:
            for k in ("sampled", "conditional"):
                require(r["pre"][k] == checks[j]["arms"][k]["pre"], "prefix mismatch")
        trials.append(r)
    return trials


def new(c, h):
    f = blind.decision("fresh", c)
    require(digest(f) == h, "decision")
    row = load(f)
    p = blind.pred("fresh", c)
    require(digest(p) == row["prediction"], "raw")
    m, kind = project(c["question"], load(p)["value"]["model"])
    require(value_digest(m) == row["model"] and kind == row["kind"], "post")
    return [
        solve(
            m,
            c["id"],
            s,
            dict(conditional=row["out"]["full"][j], sampled=row["out"]["sampled"][j]),
        )
        for j, s in enumerate(blind.SEEDS)
    ]


def cover(c, h):
    p = image.dest(c)
    require(digest(p) == h, "graph")
    z = load(p)["out"]
    a = image.adjacency(c)
    rows = []
    for j, s in enumerate(image.SEEDS):
        rec = envelope(c["id"], s, adj=a)
        require(
            rec["pre"]["conditional"] == z["gibbs"][j]
            and rec["pre"]["sampled"] == z["sampled"][j],
            "msrc replay",
        )
        rows.append(dict(**rec, eligible=True))
    return rows


def one(job):
    mode, rev, (group, c, h, b, pre) = job
    target = path(mode, c["id"])
    data = dict(id=c["id"], group=group, parent=h, rev=rev)
    if target.exists():
        require(load(target)["task"] == data, "resume")
    else:
        if group == "msrc":
            trials = cover(c, h)
        elif mode == "history":
            trials = old(c, b, h, pre)
            if trials is None:
                return None
        else:
            trials = new(c, h)
        save(target, dict(task=data, trials=trials))
    return group, c["id"], digest(target)


def replay(mode):
    key = bind(mode)
    source = historical() if mode == "history" else prospective()
    result = {}
    counts = Counter()
    with ProcessPoolExecutor(6) as pool:
        for row in pool.map(
            one, ((mode, value_digest(key), z) for z in source), chunksize=3
        ):
            if row is None:
                continue
            group, cid, h = row
            require(cid not in result, "duplicate")
            result[cid] = h
            counts[group] += 1
            if len(result) % 200 == 0:
                print(len(result), flush=True)
    target = dict(**history.EXPECTED, msrc=563) if mode == "history" else blind.COUNT
    require(counts == target, "incomplete")
    f = OUT / mode / "frozen.json"
    print("FROZEN", mode, counts, frozen.sealed(f, dict(key=key, hashes=result)))


if __name__ == "__main__":
    cmd, mode = sys.argv[1:]
    require(mode in ("history", "blind"), "subset")
    with worker_lock(OUT / mode / "worker.lock"):
        if cmd == "replay":
            replay(mode)
        elif cmd == "report":
            from .score import report

            report(mode)
        else:
            raise ValueError(cmd)
