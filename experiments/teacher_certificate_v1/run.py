"""Verify existing cards, enumerate reachable ones, then evaluate token masks."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from experiments.blind_training_v1 import data
from experiments.blind_transfer_v1 import common
from experiments.blind_transfer_v1.replay import sealed
from experiments.pvcd_cycle_v1.evidence import compatible
from experiments.contract_feedback_v1.archive import require
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    worker_lock,
    value_digest,
)
from .oracle import oracle, first_hits

OUT = common.BASE / "results/E005-1.89-90_teacher"
HERE = Path(__file__).resolve().parent
SOURCES = ("uniform", "sa", "pt", "pbit")


def records():
    require(
        digest(data.PARENT) == data.SHA
        and load(data.LOCK)["data"] == digest(data.DATA),
        "teacher",
    )
    rows = load(data.PARENT)["examples"]
    require(
        len(rows) == 360 and len({r["case"]["id"] for r in rows}) == 360,
        "training population",
    )
    key = dict(
        train=data.SHA,
        student=digest(data.LOCK),
        code={k: digest(HERE / k) for k in ("run.py", "oracle.py")},
    )
    return rows, key


def name(i):
    return OUT / "items" / f"{i:03d}.json"


def one(task):
    index, row, key = task
    path = name(index)
    r = row["case"]["id"]
    g = row["gold"]
    m = row["candidate"]
    meta = dict(index=index, id=r, key=key, row=value_digest(row))
    if path.exists():
        require(load(path)["meta"] == meta, "resume")
    else:
        streams = {"original": row["cards"], **row["source"]}
        require(set(row["source"]) == set(SOURCES), "sources")
        if compatible(m, g):
            audit = oracle(m, g)
            keep = {k: first_hits(m, g, c) for k, c in streams.items()}
        else:
            require(m is None and not any(streams.values()), "unparsed draft")
            audit = dict(total=0, both=0, possible=[], reachable=[], cards=[])
            keep = {k: [] for k in streams}
        save(path, dict(meta=meta, keep=keep, audit=audit))
    return digest(path)


def run():
    rows, key = records()
    tasks = ((i, r, key) for i, r in enumerate(rows))
    with ProcessPoolExecutor(6) as pool:
        hashes = []
        for h in pool.map(one, tasks, chunksize=1):
            hashes.append(h)
            if len(hashes) % 60 == 0:
                print("AUDIT", len(hashes), flush=True)
    print("SEALED", sealed(OUT / "frozen.json", dict(key=key, hashes=hashes)))


if __name__ == "__main__":
    with worker_lock(OUT / "worker.lock"):
        if sys.argv[1] == "enumerate":
            run()
        elif sys.argv[1] == "report":
            from .score import report

            report()
        else:
            raise ValueError(sys.argv[1])
