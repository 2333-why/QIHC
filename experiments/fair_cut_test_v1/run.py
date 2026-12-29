"""Fixed horizons on a new benchmark. The worker loads only signed edge lists."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from qihc.experiment_runtime.storage import digest, load, worker_lock
from experiments.blind_transfer_v1.replay import sealed
from experiments.contract_feedback_v1.archive import require
from experiments.fair_blocks_v1.schedule import age, trim, summary
from experiments.cut_readout_v1.kernel import greedy
from experiments.cut_readout_v1.data import SEEDS
from experiments.cut_readout_v1.run import serialize, direct
from .data import OUT, G_SHA, graphs, parse
from .weighted import masks, coloring, run as simulate

STEPS = {83: 37, 84: 400}


def key(n):
    here = Path(__file__).resolve().parent
    src = {x: digest(here / x) for x in ("run.py", "weighted.py", "data.py")}
    src.update(
        {
            k: digest(here.parent / k)
            for k in (
                "fair_blocks_v1/schedule.py",
                "cut_readout_v1/kernel.py",
                "cut_readout_v1/run.py",
            )
        }
    )
    return dict(id=n, archive=G_SHA, steps=STEPS[n], seeds=list(SEEDS), code=src)


def root(n):
    return OUT / f"E005-1.{n}"


def dest(n, name):
    return root(n) / "choices" / (name + ".json")


def solve(a, name, s, steps):
    old = masks(a, name, s, steps)
    fair = age(a.indptr, a.indices, a.shape[0], name, s, steps)
    fixed = coloring(a, name, s, steps)
    fa, rand = trim(fair, old, name, s)
    record = {}
    for label, mode, blocks in [
        ("base", "heat", old),
        ("age", "heat", fair),
        ("color", "heat", fixed),
        ("metro", "metro", old),
        ("age_metro", "metro", fair),
        ("age_small", "heat", fa),
        ("base_small", "heat", rand),
        ("single", "single", fair),
        ("greedy", "greedy", fair),
    ]:
        y, x = simulate(a, name, s, blocks, mode)
        record[label] = serialize(y)
        if label == "age":
            record["sampled"] = serialize(x)
    for r in record.values():
        direct(a, r)
    diag = {
        k: summary(a, bl)
        for k, bl in (
            ("base", old),
            ("age", fair),
            ("color", fixed),
            ("base_small", rand),
            ("age_small", fa),
        )
    }
    require(
        diag["age"]["low"] == 0
        and diag["base_small"]["draws"] == diag["age_small"]["draws"],
        "schedule",
    )
    return dict(s=s, data=record, stats=diag)


def warm():
    a = parse(b"60 3\n1 2 3\n2 3 -1\n12 24 10\n")
    greedy(a.indptr, a.indices, np.arange(60))
    simulate(a, "warm", 101, masks(a, "warm", 101, 4), "heat")
    simulate(a, "warm", 101, masks(a, "warm", 101, 4), "single")


def one(job):
    n, b, name, a = job
    p = dest(n, name)
    if p.exists():
        z = load(p)
        require(z["key"] == b and z["name"] == name, "snapshot")
        return digest(p)
    return sealed(
        p, dict(key=b, name=name, rows=[solve(a, name, s, STEPS[n]) for s in SEEDS])
    )


def run(n):
    b = key(n)
    data = graphs()
    names = sorted(data)
    warm()
    res = {}
    with ProcessPoolExecutor(6, initializer=warm) as pool:
        args = ((n, b, k, data[k]) for k in names)
        for i, (name, h) in enumerate(zip(names, pool.map(one, args), strict=True), 1):
            res[name] = h
            if i % 30 == 0:
                print("PROGRESS", n, i, flush=True)
    require(len(res) == 178, "graph count")
    print("FROZEN", n, sealed(root(n) / "frozen.json", dict(key=b, hashes=res)))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        n = int(sys.argv[2])
        with worker_lock(root(n) / "run.lock"):
            run(n)
    elif sys.argv[1] == "report":
        from .score import report

        with worker_lock(OUT / "report.lock"):
            report()
    else:
        raise ValueError("action")
