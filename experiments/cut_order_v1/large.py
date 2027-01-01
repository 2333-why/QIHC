"""Two fresh scales, paired over graph, processor, warm start and random seed."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import random

from experiments.cut_clock_v1.study import core_limit
from experiments.chain_scale_v1 import study as prior
from experiments.chain_scale_v1.study import (
    base,
    digest,
    load,
    value_digest,
    worker_lock,
    make,
    seed_for,
    setup,
)
from . import engine
from .engine import need

ID = "E005-1.161"
ROOT = base.BASE / "results/E005-1.161_order_confirmation"
PLAN = ROOT / "plan.json"
SEAL = ROOT / "frozen.json"
INPUT = Path(os.environ.get("QIHC_HOLDOUT", base.BASE / "results/E005-1.159_repeat"))
GRAPH = "d8ee9cb55973f2de00185b7670a281c202e48f527b737702d3517a99046123c3"
PANEL = "568426098f84f40293716d37af3d8b52ce7c2c8266bc5eb13ff0fb500a58eb97"
LIBRARY = "8f96c5795406549510684b3f0d4d3d6981cc3a86ba531880986a80dde0768811"
METHODS = [
    "fixed_neutral",
    "neutral",
    "site_metro",
    "prefix_metro",
    "prefix_neutral",
    "site_neutral",
    "fixed_heat",
    "prefix_heat",
    "site_heat",
    "fixed_metro",
]
CONTRASTS = {
    "order": ["fixed_neutral", "neutral"],
    "classic": ["fixed_neutral", "site_metro"],
    "prefix_m": ["fixed_neutral", "prefix_metro"],
    "prefix_n": ["fixed_neutral", "prefix_neutral"],
    "plain_n": ["fixed_neutral", "site_neutral"],
    "prefix_h": ["fixed_heat", "prefix_heat"],
    "plain_h": ["fixed_heat", "site_heat"],
    "matched_m": ["fixed_metro", "prefix_metro"],
    "law": ["fixed_neutral", "fixed_metro"],
}
CORES = (2, 6, 10, 14)
SIZES = (8192, 16384)
SEEDS = (3659, 3761, 3863)
CAP = 500
N = 1152
TOTAL = N * len(SIZES) * len(METHODS) * len(SEEDS)


def parameters():
    need(
        engine.build.check() == LIBRARY
        and len(set(METHODS)) == 10
        and set(METHODS) <= set(engine.METHODS),
        "fixed library",
    )
    return dict(
        study=ID,
        source=GRAPH,
        manifest=PANEL,
        compiler=LIBRARY,
        seed=161,
        comparisons=CONTRASTS,
        n=N,
        cores=list(CORES),
        sizes=list(SIZES),
        seeds=list(SEEDS),
        budget=CAP,
        methods=METHODS,
        modules=[digest(Path(p)) for p in (__file__, engine.__file__, prior.__file__)],
    )


def graphs():
    need(
        digest(INPUT / "graphs.json") == GRAPH
        and digest(INPUT / "manifest.json") == PANEL,
        "held-out graphs",
    )
    gs = load(INPUT / "graphs.json")
    cells = Counter((g["n"], g["density"], g["wording"]) for g in gs.values())
    need(len(gs) == N and len(cells) == 24 and set(cells.values()) == {48}, "balance")
    return gs


def assignments(gs):
    index = prior.layout(gs, len(CORES))
    work = [[j, k, b] for k, j in index.items() for b in SIZES]
    return sorted(work, key=lambda a: base.rng_seed(ID, "schedule", *a))


def jobs(key, k):
    for seed in SEEDS:
        names = list(METHODS)
        random.Random(base.rng_seed(ID, key, k, seed)).shuffle(names)
        for p, t in enumerate(names):
            yield seed, p, t, key + "/" + str(k) + "-" + str(seed) + "-" + t + ".json"


def keyof(key, k):
    return key + "-" + str(k)


def label(inputs):
    key, k, g = inputs
    n, e = make(key, g, k)
    return keyof(key, k), dict(
        n=n, m=len(e), sha=base.filekey(e), radius=core_limit(n, e)
    )


def inspect():
    p = load(PLAN)
    gs = graphs()
    need(
        p["parameters"] == parameters()
        and p["tasks"] == assignments(gs)
        and set(p["inputs"]) == {keyof(key, k) for _, key, k in p["tasks"]},
        "plan",
    )
    return p, gs, digest(PLAN)


def prepare(workers):
    with worker_lock(ROOT / "prepare.lock"):
        if PLAN.exists():
            print("LOCKED", inspect()[2])
            return
        params = parameters()
        gs = graphs()
        tasks = assignments(gs)
        inputs = {}
        jobspec = [(key, k, gs[key]) for _, key, k in tasks]
        with ProcessPoolExecutor(workers) as pool:
            for name, q in pool.map(label, jobspec):
                need(name not in inputs, "unique key")
                inputs[name] = q
                if not len(inputs) % 96:
                    print("CHECKED", len(inputs), len(tasks), flush=True)
        need(len({q["sha"] for q in inputs.values()}) == 2 * N, "different inputs")
        cfg = dict(
            parameters=params, tasks=tasks, inputs=inputs, environment=setup(CORES[0])
        )
        print("PLAN", base.seal(PLAN, cfg), max(x["radius"] for x in inputs.values()))


def graph(key, g, k, inputs):
    n, e = make(key, g, k)
    item = inputs[keyof(key, k)]
    need(
        n == item["n"] and len(e) == item["m"] and base.filekey(e) == item["sha"],
        "edges",
    )
    return n, e


def measure(file, nonce, n, e, stream, t, run=False):
    if not file.exists():
        need(run, "missing trial")
        row = engine.run(n, e, stream, t, CAP)
        base.seal(file, dict(nonce=nonce, result=row, hash=value_digest(row)))
        return row
    r = load(file)
    v = r["result"]
    need(
        r["nonce"] == nonce and r["hash"] == value_digest(v) and v["seed"] == stream,
        "binding",
    )
    return engine.check(v, n, e, t, CAP)


def run(j):
    need(j in range(len(CORES)), "shard")
    with worker_lock(ROOT / f"worker-{j}.lock"):
        p, gs, h = inspect()
        need(p["environment"] == setup(CORES[j]), "pinned hardware")
        tasks = [(key, k) for l, key, k in p["tasks"] if j == l]
        files = {}
        for i, (key, k) in enumerate(tasks, start=1):
            n, e = graph(key, gs[key], k, p["inputs"])
            shared = {s: set() for s in SEEDS}
            for seed, pos, t, rel in jobs(key, k):
                file = ROOT / "runs" / rel
                s = measure(
                    file,
                    value_digest([h, j, rel, pos]),
                    n,
                    e,
                    seed_for(key, k, seed),
                    t,
                    True,
                )["stats"]
                shared[seed].add(
                    tuple(
                        s[x]
                        for x in (
                            "warm",
                            "core_vertices",
                            "core_edges",
                            "offset",
                            "scale",
                        )
                    )
                )
                files[rel] = digest(file)
            need(all(len(v) == 1 for v in shared.values()), "same starting point")
            print(base.stamp(), j, i, len(tasks), len(files), flush=True)
        need(len(files) * len(CORES) == TOTAL, "shard coverage")
        print("DONE", j, base.seal(ROOT / f"done-{j}.json", dict(plan=h, files=files)))


def seal():
    with worker_lock(ROOT / "seal.lock"):
        p, _, h = inspect()
        books = [load(ROOT / f"done-{j}.json") for j in range(len(CORES))]
        need(all(v["plan"] == h for v in books), "all schedules")
        all_files = {}
        for j, key, k in p["tasks"]:
            for _, _, _, rel in jobs(key, k):
                x = books[j]["files"][rel]
                need(
                    rel not in all_files and digest(ROOT / "runs" / rel) == x,
                    "unchanged",
                )
                all_files[rel] = x
        need(len(all_files) == sum(len(v["files"]) for v in books) == TOTAL, "total")
        print("SEALED", TOTAL, base.seal(SEAL, dict(plan=h, files=all_files)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("prepare", "run", "seal"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--shard", type=int, choices=range(4))
    a = p.parse_args()
    if a.task == "run":
        run(a.shard)
    elif a.task == "prepare":
        prepare(a.workers)
    else:
        seal()
