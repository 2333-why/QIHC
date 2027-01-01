"""Measure deterministic completion and all prefix upper bounds before reading language decisions."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse
import ctypes as c
import os
import platform

import numpy as np
from experiments.chain_scale_v1 import study as lift
from experiments.chain_scale_v1.study import (
    base,
    digest,
    load,
    value_digest,
    worker_lock,
    need,
    SEEDS,
)
from experiments.cut_profile_v1.engine import objective, verify_edges, restore, blob
from . import build

ID = "E005-1.155"
K = 8192
N = 576
ARMS = ("sample", "order", "complete")
SWEEPS = 128
TESTS = ("blind", "copy", "both", "meaning", "order", "integral")
FACTOR = Path(os.environ["QIHC_CHAIN"]).parent / "E005-1.153_factor"
GRAPH = FACTOR / "graphs.json"
PIN = "baa0b8e1b62dabcaf41e8602afea880ad1c24ffc35f6ea49c6ffc38c46e244ae"
ROOT = base.BASE / "results/E005-1.155_coupled"
PLAN = ROOT / "plan.json"
CACHE = ROOT / "records"
FROZEN = ROOT / "frozen.json"
REPLAY = ROOT / "replayed.json"
META = ("vertices", "edges", "offset", "scale", "warm", "start", "colors", "radius")


def state():
    need(digest(GRAPH) == PIN, "graphs")
    gs = load(GRAPH)
    need(
        sorted(gs) == [f"u{i:03d}" for i in range(N)]
        and tuple(SEEDS) == (3203, 3313, 3433),
        "identity",
    )
    plan = dict(
        study=ID,
        code=digest(Path(__file__)),
        binary=build.check(),
        lift=digest(Path(lift.__file__)),
        graph=PIN,
        terms=list(META),
        k=K,
        arms=list(ARMS),
        seeds=list(SEEDS),
        tests=list(TESTS),
        sweeps=SWEEPS,
        lanes=8,
        pairs=[155, 10000],
        numpy=np.__version__,
        python=platform.python_version(),
    )
    return gs, plan


@lru_cache(None)
def lib():
    build.check()
    h = c.CDLL(str(build.LIB))
    i, p = c.c_int, c.c_void_p
    h.coupled.argtypes = [i, i, p, c.c_uint, i, i, p, p, p]
    h.coupled.restype = i
    return h


def evaluate(n, edges, stream, sweeps, scalar=False):
    verify_edges(n, edges)
    need(
        0 < stream < 2**31
        and 2 <= sweeps <= 4096
        and n <= 500000
        and len(edges) < 2000000,
        "inputs",
    )
    need(int(np.abs(edges[:, 2].astype(np.int64)).sum()) < 2**27, "objective range")
    trace = np.zeros((sweeps, 3), np.int32)
    arrays = np.zeros((3, n), np.uint8)
    meta = np.zeros(len(META), np.int32)
    rc = lib().coupled(
        n,
        len(edges),
        edges.ctypes.data,
        stream,
        sweeps,
        int(scalar),
        trace.ctypes.data,
        arrays.ctypes.data,
        meta.ctypes.data,
    )
    need(rc == 0 and int(arrays.max()) <= 1, "native replay")
    return dict(
        stream=stream,
        stats=dict(zip(META, map(int, meta))),
        history=trace.tolist(),
        masks=[blob(x) for x in arrays],
    )


def validate(row, n, edges, stream, sweeps):
    need(stream == row["stream"] and len(row["masks"]) == 3, "trial identity")
    m = row["stats"]
    v = np.array(row["history"], dtype=np.int64)
    need(
        v.shape == (sweeps, 3)
        and np.all(v[1:] >= v[:-1])
        and np.all(v[:, 1:] >= v[:, :-1]),
        "record order",
    )
    need(v[0, 0] >= m["start"] >= m["warm"] >= 0 and m["scale"] in (1, 2), "start")
    need(0 <= m["vertices"] <= n and 0 <= m["edges"] <= len(edges), "core size")
    need(
        (m["vertices"] > 0 and m["colors"] > 0 and m["radius"] > 0)
        or (m["vertices"] == 0 and np.all(v * 2 == m["offset"])),
        "completion",
    )
    for j, s in enumerate(row["masks"]):
        need(objective(restore(s, n), edges) == v[-1, j], "final assignment")


def record(name, seed):
    return CACHE / name / (str(seed) + ".json")


def load_row(f, n, edges, binding, stream):
    v = load(f)
    need(
        v["binding"] == binding and v["hash"] == value_digest(v["row"]), "changed data"
    )
    validate(v["row"], n, edges, stream, SWEEPS)
    return v["row"]


def run_graph(task):
    name, g, h, replay = task
    n, edges = lift.make(name, g, K)
    sha = base.filekey(edges)
    files = {}
    for seed in SEEDS:
        stream = lift.seed_for(name, K, seed)
        binding = value_digest([h, name, seed, n, sha, stream])
        f = record(name, seed)
        if not f.exists():
            need(not replay, "run incomplete")
            r = evaluate(n, edges, stream, SWEEPS)
            validate(r, n, edges, stream, SWEEPS)
            base.seal(f, dict(binding=binding, hash=value_digest(r), row=r))
        row = load_row(f, n, edges, binding, stream)
        if replay:
            other = evaluate(n, edges, stream, SWEEPS, True)
            need(other == row, "two implementations disagree " + name + " " + str(seed))
        files[str(seed)] = digest(f)
    return name, dict(edges=sha, records=files)


def compute(workers, replay):
    need(1 <= workers <= 8, "workers")
    with worker_lock(ROOT / "study.lock"):
        graphs, plan = state()
        h = base.seal(PLAN, plan)
        print("PLAN", h, flush=True)
        if replay:
            need(load(FROZEN)["plan"] == h, "frozen first implementation")
        tasks = [
            (name, g, h, replay)
            for name, g in sorted(graphs.items(), key=lambda t: base.rng_seed(ID, t[0]))
        ]
        completed = {}
        with ProcessPoolExecutor(workers) as pool:
            for name, x in pool.map(run_graph, tasks):
                need(name not in completed, "unique graph")
                completed[name] = x
                if not len(completed) % 12:
                    print(
                        base.stamp(),
                        "SCALAR" if replay else "VECTOR",
                        len(completed),
                        N,
                        flush=True,
                    )
        need(
            len({v["edges"] for v in completed.values()}) == len(completed) == N,
            "all graphs",
        )
        frozen = dict(plan=h, items=completed)
        if replay:
            need(frozen == load(FROZEN), "replay grid")
            print(
                "REPLAY",
                base.seal(REPLAY, dict(frozen=digest(FROZEN), trials=N * len(SEEDS))),
            )
        else:
            print("FROZEN", base.seal(FROZEN, frozen))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("run", "replay", "status"))
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if args.action == "status":
        print(
            len(list(CACHE.glob("*/*.json"))), N * 3, FROZEN.exists(), REPLAY.exists()
        )
    else:
        compute(args.workers, args.action == "replay")
