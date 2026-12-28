"""Freeze all answers for the entire MSRC_21 set before solving for reference optima."""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import sys
from qihc.experiment_runtime.storage import save, digest, value_digest, worker_lock
from experiments.contract_feedback_v1.archive import require, load
from .data import cases, adjacency, OUT, SHA, prepare, model
from .kernel import blocks, draw, serial, min_degree

SEEDS = (401, 421, 443)


def version():
    p = Path(__file__)
    return value_digest(
        [SHA, list(SEEDS)]
        + [digest(p.with_name(k + ".py")) for k in ("run", "data", "kernel")]
    )


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def validate_against_general(c, s, out):
    """The first graph in every 50 must reproduce the unmodified general kernels."""
    from experiments.conditional_search_v1.block import factors
    from experiments.conditional_archive_v1.readout import prefix
    from experiments.conditional_dynamics_v1.run import alternative
    from experiments.feedback_blocks_v1.kernel import heat
    from experiments.matched_blocks_v1.masks import bijections, linear
    from experiments.stage_control_v1.policy import displaced_prefix

    m = model(c)
    f = factors(m)
    cid = c["id"]
    args = m, f, cid, s
    check = dict(
        gibbs=prefix(*args)[0],
        sampled=prefix(*args, False, False)[0],
        metro=prefix(*args, True)[0],
        single=heat(*args, False, True),
        greedy=alternative(*args, "greedy"),
        coin=alternative(*args, "coin"),
        degree=displaced_prefix(
            m, f, linear(m), cid, s, bijections(f[1], cid, s)["by_degree"]
        ),
    )
    for k, x in check.items():
        require(x == out[k], f"specialization differs: {cid} {s} {k}")


def one(job):
    i, c, b = job
    p = dest(c)
    if p.exists():
        require(load(p)["code"] == b, "stale version")
        return digest(p)
    cid = c["id"]
    a = adjacency(c)
    sums = []
    results = defaultdict(list)
    for s in SEEDS:
        sets = blocks(a, cid, s)
        count = sum(map(len, sets))
        sums.append(count)
        row = {}
        for k in ("gibbs", "greedy", "coin", "metro", "degree"):
            x, visited = draw(a, cid, s, sets, k)
            row[k] = x
            if k == "gibbs":
                row["sampled"] = visited
        row["single"] = serial(a, cid, s, 111)
        row["matched_draws"] = serial(a, cid, s, count)
        row["min_degree"] = min_degree(a)
        if i % 50 == 0:
            validate_against_general(c, s, row)
        for k, x in row.items():
            results[k].append(x)
    save(p, dict(code=b, id=cid, slots=sums, out=results))
    return digest(p)


def replay():
    b = version()
    args = [(i, c, b) for i, c in enumerate(cases())]
    hs = []
    with ProcessPoolExecutor(8) as pool:
        for i, h in enumerate(pool.map(one, args, chunksize=1), 1):
            hs.append(h)
            if i % 50 == 0:
                print("progress", i, flush=True)
    p = OUT / "frozen.json"
    v = dict(code=b, hashes=hs)
    if p.exists():
        require(load(p) == v, "old freeze")
    else:
        save(p, v)
    print("done", digest(p))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        print(sum(dest(c).exists() for c in cases()), "of 563")
    else:
        with worker_lock(OUT / "run.lock"):
            if cmd == "prepare":
                prepare()
            elif cmd == "replay":
                replay()
            elif cmd in ("report", "solve"):
                from .score import report, solve

                (solve if cmd == "solve" else report)()
            else:
                raise ValueError(cmd)
