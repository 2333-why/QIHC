"""Static input hashes, time budgets and solver order precede the measurements."""

from pathlib import Path
import argparse
import os
import sys
from importlib import metadata
import numpy as np
from experiments.scale_cut_v1.build import BASE
from experiments.scale_cut_v1 import study as base
from experiments.scale_cut_v1.engines import need, objective, check, restore
from qihc.experiment_runtime.storage import digest, load, value_digest, worker_lock
from .graphs import GSET, HERE, SOURCE, collection, make, SIZES
from .timed import SEEDS, ARMS, BUDGETS, run
from . import graphs, timed

OUT = {
    "lift": BASE / "results/E005-1.136_lifts",
    "gset": BASE / "results/E005-1.137_gset",
}


def environment(core):
    x = base.setup(core)
    x.pop("core")
    x["packages"]["highspy"] = metadata.version("highspy")
    x["runner"] = {
        f: digest(HERE / f) for f in ["graphs.py", "study.py", "timed.py", "highs.py"]
    }
    return x


def instance_key(study, name, k):
    return f"{name}x{k}" if study == "lift" else name


def prepare(study, cores):
    root = OUT[study]
    need(cores and len(cores) == len(set(cores)), "separate processors")
    with worker_lock(root / "prepare.lock"):
        c = collection(study)
        env = environment(cores[0])
        keys = sorted(c, key=lambda t: base.rng_seed("partition", study, t))
        sizes = SIZES if study == "lift" else (1,)
        assignments = {name: i % len(cores) for i, name in enumerate(keys)}
        # Verify every graph before starting any worker.
        plan = []
        for name in keys:
            for k in sizes:
                n, e = make(study, c, name, k)
                item = dict(
                    template=name,
                    k=k,
                    id=instance_key(study, name, k),
                    n=n,
                    m=len(e),
                    graph=base.filekey(e),
                    shard=assignments[name],
                )
                plan.append(item)
        params = dict(
            version=1,
            study=study,
            cores=list(cores),
            arms=list(ARMS),
            budgets=list(BUDGETS),
            seeds=list(SEEDS),
            items=plan,
            env=env,
            manifest=digest(SOURCE if study == "lift" else GSET),
        )
        print(
            base.stamp(),
            "PREPARED",
            len(plan),
            base.seal(root / "plan.json", params),
            flush=True,
        )


def get_plan(study):
    root = OUT[study]
    p = load(root / "plan.json")
    h = digest(root / "plan.json")
    c = collection(study)
    need(
        p["study"] == study
        and p["manifest"] == digest(SOURCE if study == "lift" else GSET),
        "input",
    )
    need(
        p["arms"] == list(ARMS)
        and p["budgets"] == list(BUDGETS)
        and p["seeds"] == list(SEEDS),
        "protocol",
    )
    sizes = SIZES if study == "lift" else (1,)
    expected = {(name, k) for name in c for k in sizes}
    need(
        len(p["items"]) == len(expected)
        and {(i["template"], i["k"]) for i in p["items"]} == expected,
        "population",
    )
    need(
        all(i["id"] == instance_key(study, i["template"], i["k"]) for i in p["items"]),
        "instance label",
    )
    return root, c, p, h


def cases(p, j):
    pairs = [(i, s) for i in p["items"] if i["shard"] == j for s in p["seeds"]]
    return sorted(
        pairs, key=lambda t: base.rng_seed("job", p["study"], t[0]["id"], t[1])
    )


def inputs(p, c, i):
    n, e = make(p["study"], c, i["template"], i["k"])
    need((n, len(e), base.filekey(e)) == (i["n"], i["m"], i["graph"]), "graph identity")
    return n, e


def execute(study, j):
    root, c, p, h = get_plan(study)
    need(0 <= j < len(p["cores"]), "unknown shard")
    with worker_lock(root / f"worker-{j}.lock"):
        core = p["cores"][j]
        need(
            p["env"] == environment(core), "restore pinned code, environment and binary"
        )
        base.freeze(ARMS)
        results = []
        jobs = cases(p, j)
        print(base.stamp(), "BEGIN", h, j, len(jobs), core, flush=True)
        for i, s in jobs:
            n, e = inputs(p, c, i)
            results.append(
                base.instance(
                    root,
                    h,
                    i["id"],
                    s,
                    n,
                    e,
                    ARMS,
                    BUDGETS,
                    core,
                    runner=run,
                    quiet=True,
                )
            )
            print(base.stamp(), "TRIAL", len(results), "/", len(jobs), flush=True)
        print(
            base.stamp(),
            "DONE",
            j,
            base.seal(root / f"done-{j}.json", dict(plan=h, items=results)),
            flush=True,
        )


def status(study):
    root, c, p, h = get_plan(study)
    for j in range(len(p["cores"])):
        jobs = cases(p, j)
        n = sum(
            sum(
                f.name != "initial.json"
                for f in (root / "raw" / i["id"] / str(s)).glob("*.json")
            )
            for i, s in jobs
        )
        print(
            base.stamp(),
            study,
            j,
            n,
            "/",
            len(jobs) * len(ARMS),
            "done",
            (root / f"done-{j}.json").exists(),
        )
    print("sealed", (root / "frozen.json").exists())


def verify_trial(root, runid, i, seed, core, receipt, n, e):
    fold = root / "raw" / i["id"] / str(seed)
    key = dict(
        id=i["id"], seed=seed, graph=i["graph"], n=n, m=len(e), run_id=runid, core=core
    )
    ini = fold / "initial.json"
    first = load(ini)
    need(
        first["key"] == key
        and first["order"]
        == sorted(ARMS, key=lambda a: base.rng_seed("arm", i["id"], seed, a)),
        "initial",
    )
    warm = restore(first["x"], n)
    need(objective(warm, e) == first["v"], "warm value")
    key.update(initial=digest(ini))
    need(
        receipt == dict(hashes=receipt["hashes"], **key)
        and set(receipt["hashes"]) == set(ARMS),
        "complete",
    )
    rows = {}
    for a in ARMS:
        f = fold / (a + ".json")
        r = load(f)
        need(
            digest(f) == receipt["hashes"][a] and r["sha"] == value_digest(r["row"]),
            "seal",
        )
        need(
            r["key"] == dict(key, arm=a, rng=base.rng_seed("search", i["id"], seed)),
            "row identity",
        )
        out = check(r["row"], e, warm, BUDGETS, first["warm_ms"])
        need(out["solve_ms"] >= BUDGETS[-1] or out["certified"], "coverage")
        need(
            not out["certified"]
            or (
                out["solve_ms"] <= BUDGETS[-1]
                and round(out["ub"]) == out["search"][-1]["v"]
            ),
            "invalid certificate",
        )
        if a == "heat" or a == "metro":
            for k in ("", "_total"):
                need(
                    all(
                        x["v"] >= y["v"]
                        for x, y in zip(
                            out["total" if k else "search"], out["sample" + k]
                        )
                    ),
                    "record bound",
                )
        rows[a] = out
    return first, rows


def seal(study):
    root, c, p, h = get_plan(study)
    with worker_lock(root / "seal.lock"):
        shards = {}
        for j, core in enumerate(p["cores"]):
            path = root / f"done-{j}.json"
            shard = load(path)
            pairs = cases(p, j)
            need(
                shard["plan"] == h and len(pairs) == len(shard["items"]),
                "worker completion",
            )
            for (i, s), rec in zip(pairs, shard["items"]):
                verify_trial(root, h, i, s, core, rec, *inputs(p, c, i))
            shards[str(j)] = digest(path)
        print(
            base.stamp(),
            "SEALED",
            base.seal(root / "frozen.json", dict(plan=h, shards=shards)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "status", "seal"])
    p.add_argument("study", choices=list(OUT))
    p.add_argument("--cores", type=int, nargs="+")
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.study, a.cores)
    elif a.action == "run":
        execute(a.study, a.shard)
    elif a.action == "status":
        status(a.study)
    else:
        seal(a.study)
