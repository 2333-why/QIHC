"""Training-only probes. Do not read oracle masks until the new witnesses are sealed."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from experiments.blind_training_v1.data import PARENT, SHA, BASE
from experiments.blind_transfer_v1.replay import sealed
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    worker_lock,
    value_digest,
)
from experiments.contract_feedback_v1.archive import require
from .probe import probe, SEEDS, ARMS

HERE = Path(__file__).resolve().parent
OUT = BASE / "results/E005-1.91_targets"


def inputs():
    require(digest(PARENT) == SHA, "training source")
    tasks = [
        (r["case"]["id"], r["candidate"], r["gold"]) for r in load(PARENT)["examples"]
    ]
    require(len(tasks) == 360, "training count")
    key = dict(
        sha=SHA,
        scripts=[
            digest(HERE / k)
            for k in ("run.py", "probe.py", "../teacher_certificate_v1/oracle.py")
        ],
    )
    return tasks, key


def name(i):
    return OUT / "choices" / f"{i:03d}.json"


def trial(task):
    i, (cid, m, g), key = task
    meta = dict(index=i, id=cid, models=value_digest([m, g]), code=key)
    p = name(i)
    if p.exists():
        require(load(p)["meta"] == meta, "resume version")
    else:
        trials = (
            []
            if m is None
            else [{a: probe(m, g, cid, s, a) for a in ARMS} for s in SEEDS]
        )
        save(p, dict(meta=meta, trials=trials))
    return digest(p)


def replay():
    rows, key = inputs()
    hashes = []
    with ProcessPoolExecutor(6) as pool:
        for h in pool.map(trial, ((j, r, key) for j, r in enumerate(rows))):
            hashes.append(h)
            if len(hashes) % 60 == 0:
                print("WITNESSES", len(hashes), flush=True)
    print("SEALED", sealed(OUT / "frozen.json", dict(key=key, hashes=hashes)))


if __name__ == "__main__":
    with worker_lock(OUT / "worker.lock"):
        if sys.argv[1] == "replay":
            replay()
        elif sys.argv[1] == "report":
            from .score import report

            report()
        else:
            raise ValueError(sys.argv[1])
