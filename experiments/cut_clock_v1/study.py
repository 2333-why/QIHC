"""Freeze each workload before scheduling paired, single-core measurements."""

import argparse
from collections import Counter
from pathlib import Path
import random

import numpy as np

from experiments.chain_scale_v1 import study as old, report as reference
from experiments.chain_witness_v1 import study as writers
from experiments.cut_neutral_v1 import engine
from experiments.cut_neutral_v1.engine import need
from experiments.chain_scale_v1.study import (
    SEEDS,
    CAP,
    N,
    base,
    digest,
    load,
    value_digest,
    worker_lock,
    seed_for,
    make,
    verify_edges,
    instantiate,
    templates,
)

ID = "E005-1.152"
ROOT = base.BASE / "results/E005-1.152_clock"
PLAN = ROOT / "plan.json"
SEAL = ROOT / "frozen.json"
CACHE = ROOT / "runs"
WRITERS = "9cda2283552e0b2c9939fbf4202048a755e29abc087664a641bcd458857243aa"
SCALES = (4096, 8192)
CORES = (4, 12)
ARMS = ("heat", "neutral", "metro", "site_heat", "site_neutral", "site_metro")
TESTS = ("zero", "same_neutral", "cyclic", "same_heat", "previous_heat", "portfolio")
EXPECTED = (N + 14) * len(SCALES) * len(SEEDS) * len(ARMS)


def parameters():
    need(
        digest(writers.PLAN) == WRITERS and digest(old.PLAN) == reference.PIN,
        "frozen inputs",
    )
    need(
        engine.METHODS == ARMS
        and N == 576
        and CAP == 500
        and tuple(SEEDS) == (3203, 3313, 3433),
        "conditions",
    )
    return dict(
        id=ID,
        graph=digest(old.GRAPH),
        code=digest(Path(__file__)),
        backend=digest(Path(engine.__file__)),
        binary=engine.build.check(),
        scale=digest(Path(old.__file__)),
        profiles=reference.PIN,
        routes=WRITERS,
        arms=list(ARMS),
        tests=list(TESTS),
        cores=list(CORES),
        seeds=list(SEEDS),
        sizes=list(SCALES),
        expected=EXPECTED,
        deadline=CAP,
        seed=152,
        draws=10000,
    )


def inputs():
    graphs = templates()
    criteria = load(writers.PLAN)["routes"]
    labels = {name: criteria[name]["labels"]["fresh"] for name in graphs}
    counts = Counter("new" if len(a) == 64 else a for a in labels.values())
    need(counts == {"original": 540, "invalid": 22, "new": 14}, "writer routes")
    weights = {}
    for name, z in labels.items():
        if len(z) == 64:
            edges = criteria[name]["unique"][z]["edges"]
            need(value_digest(edges) == z, "signed program key")
            weights[name] = edges
    return graphs, labels, weights


def generate(name, g, k, tag, weights):
    need(tag in ("gold", "new") and k in SCALES, "job")
    if tag == "gold":
        return make(name, g, k)
    n = g["n"] * k
    e = instantiate(name, g["n"], weights[name], k)
    verify_edges(n, e)
    return n, e


def plan_jobs(gs, weights):
    # Keep the two sizes and all methods on a single physical core per graph.
    assignment = old.layout(gs, len(CORES))
    out = []
    for tag in ("gold", "new"):
        for name in sorted(gs) if tag == "gold" else sorted(weights):
            for size in SCALES:
                out.append((assignment[name], name, size, tag))
    return sorted(out, key=lambda v: (v[3], base.rng_seed(ID, *v)))


def group_key(name, k, tag):
    return f"{name}/{k}-{tag}"


def core_limit(n, e):
    init = np.zeros(n, np.uint8)
    _, idx, links, _ = engine.baseline.profile(n, e, 3, init)
    totals = np.zeros(len(idx), np.int64)
    for col in (0, 1):
        np.add.at(totals, links[:, col], abs(links[:, 2]))
    bound = int(totals.max(initial=0))
    need(bound <= 127, "local-field overflow")
    return bound


def verify_graph(item):
    name, k, tag, g, weights, upstream = item
    n, e = generate(name, g, k, tag, weights)
    sha = base.filekey(e)
    if k == 4096 and tag == "gold":
        need(sha == upstream, "common edges")
    return group_key(name, k, tag), dict(sha=sha, bound=core_limit(n, e), m=len(e))


def initialize(workers):
    with worker_lock(ROOT / "prepare.lock"):
        from concurrent.futures import ProcessPoolExecutor

        cfg = parameters()
        graphs, labels, weights = inputs()
        p = load(old.PLAN)
        jobs = plan_jobs(graphs, weights)
        args = [
            (
                name,
                k,
                tag,
                graphs[name],
                {name: weights[name]} if tag == "new" else {},
                p["hashes"][name]["4096"],
            )
            for j, name, k, tag in jobs
        ]
        checks = {}
        with ProcessPoolExecutor(workers) as pool:
            for key, result in pool.map(verify_graph, args):
                need(key not in checks, "duplicate graph")
                checks[key] = result
                if len(checks) % 96 == 0:
                    print("VERIFIED", len(checks), flush=True)
        need(
            len({v["sha"] for v in checks.values()}) == len(checks) == 1180,
            "unique workloads",
        )
        env = old.setup(CORES[0])
        plan = dict(
            cfg,
            environment=env,
            labels=labels,
            inputs=checks,
            jobs=[list(x) for x in jobs],
        )
        print("MAXIMUM", max(v["bound"] for v in checks.values()))
        print("PLAN", base.seal(PLAN, plan))


def state():
    p = load(PLAN)
    f = parameters()
    graphs, labels, weights = inputs()
    jobs = plan_jobs(graphs, weights)
    need(
        all(p[k] == v for k, v in f.items())
        and labels == p["labels"]
        and p["jobs"] == [list(a) for a in jobs],
        "plan binding",
    )
    need(
        set(p["inputs"]) == {group_key(name, k, tag) for j, name, k, tag in jobs},
        "jobs",
    )
    return p, graphs, weights, digest(PLAN)


def sequence(name, k, tag):
    for seed in SEEDS:
        arms = list(ARMS)
        random.Random(base.rng_seed(ID, "order", name, k, tag, seed)).shuffle(arms)
        for pos, a in enumerate(arms):
            yield seed, pos, a


def key(name, k, tag, seed, arm):
    return f"{group_key(name,k,tag)}-{seed}-{arm}.json"


def measurement(file, nonce, n, e, stream, arm, run):
    if not file.exists():
        need(run, "missing record")
        row = engine.run(n, e, stream, arm, CAP)
        base.seal(file, dict(nonce=nonce, result=row, hash=value_digest(row)))
    r = load(file)
    v = r["result"]
    need(
        r["nonce"] == nonce and r["hash"] == value_digest(v) and v["seed"] == stream,
        "resume",
    )
    return engine.check(v, n, e, arm, CAP)


def run(j):
    p, graphs, weights, h = state()
    need(j in range(len(CORES)), "worker index")
    with worker_lock(ROOT / f"worker-{j}.lock"):
        need(old.setup(CORES[j]) == p["environment"], "hardware and version")
        jobs = [a for a in p["jobs"] if a[0] == j]
        hashes = {}
        for i, (_, name, k, tag) in enumerate(jobs):
            n, e = generate(name, graphs[name], k, tag, weights)
            check = p["inputs"][group_key(name, k, tag)]
            need(base.filekey(e) == check["sha"] and len(e) == check["m"], "edges")
            for seed, pos, a in sequence(name, k, tag):
                rel = key(name, k, tag, seed, a)
                file = CACHE / rel
                nonce = value_digest([h, j, rel, pos])
                measurement(file, nonce, n, e, seed_for(name, k, seed), a, True)
                hashes[rel] = digest(file)
            print(base.stamp(), j, i + 1, len(jobs), len(hashes), flush=True)
        print("DONE", j, base.seal(ROOT / f"done-{j}.json", dict(plan=h, files=hashes)))


def seal():
    with worker_lock(ROOT / "seal.lock"):
        p, gs, w, h = state()
        ledger = {}
        for j in range(len(CORES)):
            ready = load(ROOT / f"done-{j}.json")
            need(ready["plan"] == h, "worker plan")
            files = ready["files"]
            names = set()
            for z, name, k, tag in p["jobs"]:
                if z != j:
                    continue
                for seed, pos, a in sequence(name, k, tag):
                    rel = key(name, k, tag, seed, a)
                    need(
                        rel not in ledger and digest(CACHE / rel) == files[rel],
                        "checksum",
                    )
                    names.add(rel)
                    ledger[rel] = files[rel]
            need(set(files) == names, "worker coverage")
        need(len(ledger) == EXPECTED, "total timing count")
        print("LOCKED", base.seal(SEAL, dict(plan=h, files=ledger)))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("action", choices=("prepare", "run", "seal", "status"))
    a.add_argument("--shard", type=int)
    a.add_argument("--workers", type=int, default=2)
    args = a.parse_args()
    if args.action == "prepare":
        need(1 <= args.workers <= 4, "precheck worker count")
        initialize(args.workers)
    if args.action == "run":
        run(args.shard)
    if args.action == "seal":
        seal()
    if args.action == "status":
        print(len(list(CACHE.glob("*/*.json"))), EXPECTED, SEAL.exists())
