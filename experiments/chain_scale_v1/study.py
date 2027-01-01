"""Single-core, paired comparisons. A seed on a graph always belongs to one physical run."""

import argparse
import os
import platform
from pathlib import Path
import random
import sys

import numpy as np
from experiments.cut_profile_v1 import engine, pilot
from experiments.cut_profile_v1.engine import (
    ARMS,
    need,
    objective,
    restore,
    verify_edges,
)
from experiments.scale_cut_v1 import study as base
from qihc.experiment_runtime.storage import load, worker_lock, digest, value_digest

ID = "E005-1.145"
ROOT = base.BASE / "results/E005-1.145_profile"
PLAN = ROOT / "plan.json"
FROZEN = ROOT / "frozen.json"
GRAPH = pilot.CHAIN / "graphs.json"
SEEDS = (3203, 3313, 3433)
SCALES = (128, 4096)
CAP = 500
TESTS = (
    "profile",
    "triangle",
    "plain_cyclic",
    "matched_cyclic",
    "profile_cyclic",
    "growth",
)
N = 576


def templates():
    need(digest(GRAPH) == pilot.GRAPH_SHA, "input graphs")
    data = load(GRAPH)
    need(sorted(data) == [f"z{i:03d}" for i in range(N)], "graph IDs")
    return data


def instantiate(name, n, weighted, k):
    key = f"{ID}:{name}:{k}"
    edges = np.empty((len(weighted), k, 3), dtype=np.int32)
    steps = np.arange(k, dtype=np.int32)
    # An edge always receives the same matching, even for an imperfect writer.
    for z, (i, j, w) in enumerate(weighted):
        need(0 <= i < j < n and int(w) == w and w, "template edge")
        rng = np.random.default_rng(base.rng_seed("wire", key, i, j))
        edges[z, :, 0] = i * k + steps
        edges[z, :, 1] = j * k + rng.permutation(k)
        edges[z, :, 2] = w
    edges = edges.reshape(-1, 3)
    perm = np.random.default_rng(base.rng_seed("shuffle", key)).permutation(n * k)
    edges[:, :2] = np.sort(perm[edges[:, :2]], axis=1)
    return np.ascontiguousarray(edges[np.lexsort((edges[:, 1], edges[:, 0]))])


def make(name, g, k):
    e = instantiate(name, g["n"], [(i, j, 1) for i, j in g["edges"]], k)
    n = g["n"] * k
    verify_edges(n, e)
    return n, e


def settings():
    return dict(
        id=ID,
        graph=pilot.GRAPH_SHA,
        arms=list(ARMS),
        seeds=list(SEEDS),
        sizes=list(SCALES),
        budget=CAP,
        tests=list(TESTS),
        resamples=10000,
        seed=145,
        n=N,
        study=digest(Path(__file__)),
        engine=digest(Path(engine.__file__)),
        pilot=digest(Path(pilot.__file__)),
    )


def setup(core):
    env = pilot.setup(core)
    env.pop("core")
    return env


def layout(graphs, n):
    order = sorted(graphs, key=lambda g: base.rng_seed("dispatch", ID, g))
    return {name: i % n for i, name in enumerate(order)}


def init(cores):
    need(cores and len(set(cores)) == len(cores), "separate CPUs")
    with worker_lock(ROOT / "prepare.lock"):
        data = templates()
        p = dict(
            settings(),
            cores=cores,
            environment=setup(cores[0]),
            dispatch=layout(data, len(cores)),
        )
        h = {}
        for i, (name, g) in enumerate(data.items()):
            h[name] = {str(k): base.filekey(make(name, g, k)[1]) for k in SCALES}
            if (i + 1) % 96 == 0:
                print("INPUT", i + 1, flush=True)
        need(
            len({v for z in h.values() for v in z.values()}) == len(SCALES) * N,
            "unique inputs",
        )
        print("PREPARED", base.seal(PLAN, dict(p, hashes=h)), flush=True)


def plan():
    p = load(PLAN)
    need(all(p[k] == v for k, v in settings().items()), "plan changed")
    data = templates()
    need(
        p["dispatch"] == layout(data, len(p["cores"]))
        and set(p["hashes"]) == set(data),
        "assignment",
    )
    return p, data, digest(PLAN)


def items(p, j):
    return [
        (name, k)
        for name, z in p["dispatch"].items()
        if z == j
        for k in sorted(SCALES, key=lambda k: base.rng_seed("size", name, k))
    ]


def seed_for(name, k, seed):
    return base.rng_seed("trial", ID, name, k, seed) or 1


def tasks(name, k):
    for seed in SEEDS:
        a = list(ARMS)
        random.Random(base.rng_seed("arms", name, k, seed)).shuffle(a)
        for method in a:
            yield seed, method


def path(name, k, seed, method):
    return ROOT / "runs" / name / f"{k}-{seed}-{method}.json"


def record(p, file, nonce, n, e, seed, method, execute):
    if file.exists():
        row = load(file)
        result = row["result"]
        need(
            row["nonce"] == nonce
            and row["sha"] == value_digest(result)
            and result["seed"] == seed,
            "changed result",
        )
        engine.check(result, n, e, method, CAP)
        return digest(file)
    need(execute, "missing run " + file.name)
    result = engine.run(n, e, seed, method, CAP)
    return base.seal(file, dict(nonce=nonce, sha=value_digest(result), result=result))


def run(j):
    p, data, h = plan()
    need(0 <= j < len(p["cores"]), "shard")
    with worker_lock(ROOT / f"worker-{j}.lock"):
        need(setup(p["cores"][j]) == p["environment"], "environment")
        hashes = {}
        jobs = items(p, j)
        for i, (name, k) in enumerate(jobs):
            n, e = make(name, data[name], k)
            need(base.filekey(e) == p["hashes"][name][str(k)], "recreated input")
            for s, m in tasks(name, k):
                file = path(name, k, s, m)
                key = f"{name}/{file.name}"
                nonce = value_digest([h, key, j])
                hashes[key] = record(
                    p, file, nonce, n, e, seed_for(name, k, s), m, True
                )
            print(base.stamp(), j, i + 1, len(jobs), len(hashes), flush=True)
        print(
            "DONE", j, base.seal(ROOT / f"done-{j}.json", dict(plan=h, hashes=hashes))
        )


def seal():
    with worker_lock(ROOT / "seal.lock"):
        p, data, h = plan()
        locks = {}
        for j, _ in enumerate(p["cores"]):
            done = ROOT / f"done-{j}.json"
            results = load(done)
            need(results["plan"] == h, "worker header")
            hashes = results["hashes"]
            count = 0
            for name, k in items(p, j):
                for s, m in tasks(name, k):
                    file = path(name, k, s, m)
                    key = f"{name}/{file.name}"
                    need(digest(file) == hashes[key], "worker ledger")
                    count += 1
            need(len(hashes) == count, "count")
            locks[str(j)] = digest(done)
        print("FROZEN", base.seal(FROZEN, dict(plan=h, shards=locks)))


def status():
    p, data, h = plan()
    for j in range(len(p["cores"])):
        tasks_here = items(p, j)
        expected = len(tasks_here) * len(ARMS) * len(SEEDS)
        completed = sum(
            len(list((ROOT / "runs" / g).glob(f"{k}-*.json"))) for g, k in tasks_here
        )
        print(j, completed, expected, "sealed", (ROOT / f"done-{j}.json").is_file())
    print("frozen", FROZEN.is_file())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run", "status", "seal"))
    parser.add_argument("--shard", type=int)
    parser.add_argument("--cores", type=int, nargs="+")
    args = parser.parse_args()
    if args.action == "run":
        run(args.shard)
    elif args.action == "prepare":
        init(args.cores)
    else:
        {"status": status, "seal": seal}[args.action]()
