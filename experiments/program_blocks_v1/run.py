"""Bind the policy to the existing frozen decisions. Read scores only in report()."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from experiments.order_envelope_v1 import run as parent
from experiments.contract_feedback_v1.projection import project
from qihc.experiment_runtime.storage import (
    save,
    load,
    digest,
    value_digest,
    worker_lock,
)
from experiments.contract_feedback_v1.archive import require
from experiments.blind_transfer_v1 import common as blind
from experiments.blind_transfer_v1.replay import sealed
from .schedule import solve

OUT = parent.BASE / "results/E005-1.85_schedules"
HERE = Path(__file__).resolve().parent


def bind(mode):
    p = parent.OUT / mode / "frozen.json"
    z = load(p)
    require(z["key"] == parent.bind(mode), "parent version")
    code = {k: digest(HERE / k) for k in ("run.py", "schedule.py")}
    for k in (
        "fair_blocks_v1/schedule.py",
        "fair_cut_test_v1/weighted.py",
        "cut_readout_v1/kernel.py",
    ):
        code[k] = digest(HERE.parent / k)
    return dict(code=code, source=digest(p), mode=mode), z["hashes"]


def path(mode, cid):
    return OUT / mode / "decisions" / (cid + ".json")


def one(job):
    key, h, (ds, c, old, rec, _) = job
    cid = c["id"]
    mode = key["mode"]
    entry = parent.path(mode, cid)
    require(digest(entry) == h, "parent changed")
    ref = load(entry)
    require(ref["task"]["parent"] == old and ref["task"]["group"] == ds, "bindings")
    target = path(mode, cid)
    meta = dict(id=cid, group=ds, version=value_digest(key), parent=h)
    if target.is_file():
        require(load(target)["task"] == meta, "resume")
    else:
        adj = m = None
        seeds = blind.SEEDS
        if ds == "msrc":
            seeds = parent.image.SEEDS
            adj = parent.image.adjacency(c)
        elif mode == "history":
            require(tuple(seeds) == tuple(parent.history.SEEDS), "seeds")
            m = parent.history.models(c, rec)["fresh_post"]
        else:
            f = blind.decision("fresh", c)
            require(digest(f) == old, "sealed raw")
            z = load(f)
            p = blind.pred("fresh", c)
            require(digest(p) == z["prediction"], "prediction")
            m, kind = project(c["question"], load(p)["value"]["model"])
            require(value_digest(m) == z["model"] and kind == z["kind"], "model")
        trials = [
            solve(cid, s, r, m, adj) for s, r in zip(seeds, ref["trials"], strict=True)
        ]
        save(target, dict(task=meta, trials=trials))
    return cid, ds, digest(target)


def replay(mode):
    key, pin = bind(mode)
    src = parent.historical() if mode == "history" else parent.prospective()
    work = ((key, pin[r[1]["id"]], r) for r in src if r[1]["id"] in pin)
    rows = {}
    count = Counter()
    with ProcessPoolExecutor(6) as pool:
        for cid, ds, h in pool.map(one, work, chunksize=3):
            require(cid not in rows, "duplicate")
            rows[cid] = h
            count[ds] += 1
            if len(rows) % 200 == 0:
                print(len(rows), flush=True)
    require(set(rows) == set(pin), "coverage")
    require(
        count
        == (
            dict(**parent.history.EXPECTED, msrc=563)
            if mode == "history"
            else blind.COUNT
        ),
        "groups",
    )
    sha = sealed(OUT / mode / "frozen.json", dict(key=key, hashes=rows))
    print("FROZEN", mode, count, sha)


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
