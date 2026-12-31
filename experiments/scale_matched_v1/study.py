"""Record all timings and decisions before scoring. Size and tests are fixed."""

import argparse
import numpy as np
from experiments.scale_cut_v1 import study as base
from experiments.scale_cut_v1.engines import verify_edges, need, restore, objective
from experiments.scale_transfer_v1 import graphs, study as panel
from qihc.experiment_runtime.storage import digest, value_digest, worker_lock, load
from .engines import ARMS, BLOCK, run, compiled, checked
from .build import HERE, LIB, fingerprint

K = 1024
SEEDS = (101, 211, 307)
BUDGETS = (25, 100, 500, 2000)
ROOT = base.BASE / "results/E005-1.139_matched"
LABEL = "E005-1.139"
TESTS = ("special25", "augmented25", "short_minus_long", "completion25", "metro25")


def environment(core):
    env = base.setup(core)
    env.pop("core")
    compiled()
    env.update(
        matched=fingerprint(),
        binary_matched=digest(LIB),
        lifted=digest(graphs.HERE / "graphs.py"),
        runner={f.name: digest(f) for f in sorted(HERE.glob("*.py"))},
    )
    return env


def inputs(name, d, k=K):
    n, e = graphs.lift(LABEL + ":" + name, d, k)
    seed = base.rng_seed("vertex", LABEL, name, k)
    u = np.random.default_rng(seed).permutation(n).astype(np.int32)
    e[:, :2] = np.sort(u[e[:, :2]], axis=1)
    e = np.ascontiguousarray(e[np.lexsort((e[:, 1], e[:, 0]))])
    verify_edges(n, e)
    return n, e


def protocol():
    return dict(
        study=LABEL,
        K=K,
        manifest=digest(graphs.SOURCE),
        arms=list(ARMS),
        budgets=list(BUDGETS),
        seeds=list(SEEDS),
        primary="inclusive",
        tests=list(TESTS),
    )


def prepare(cores):
    need(cores and len(cores) == len(set(cores)), "separate cores")
    with worker_lock(ROOT / "prepare.lock"):
        env = environment(cores[0])
        src = graphs.collection("lift")
        items = []
        for idx, name in enumerate(
            sorted(src, key=lambda g: base.rng_seed("order", LABEL, g))
        ):
            n, e = inputs(name, src[name])
            items.append(
                dict(
                    id=name + "x" + str(K),
                    template=name,
                    n=n,
                    m=len(e),
                    graph=base.filekey(e),
                    shard=idx % len(cores),
                )
            )
        need(len(items) == 72, "population")
        p = dict(**protocol(), cores=list(cores), items=items, env=env)
        print(base.stamp(), "PLAN", base.seal(ROOT / "plan.json", p))


def state():
    p = load(ROOT / "plan.json")
    src = graphs.collection("lift")
    need(all(p[key] == x for key, x in protocol().items()), "different protocol")
    need(
        len(p["items"]) == len(src) == 72
        and set(src) == {x["template"] for x in p["items"]},
        "templates",
    )
    need(
        all(
            x["id"] == x["template"] + "x" + str(K)
            and 0 <= x["shard"] < len(p["cores"])
            for x in p["items"]
        ),
        "partition",
    )
    return p, src, digest(ROOT / "plan.json")


def instance(src, x):
    n, e = inputs(x["template"], src[x["template"]])
    need((n, len(e), base.filekey(e)) == (x["n"], x["m"], x["graph"]), "graph hash")
    return n, e


def execute(j):
    p, src, h = state()
    need(0 <= j < len(p["cores"]), "shard")
    with worker_lock(ROOT / f"worker-{j}.lock"):
        core = p["cores"][j]
        need(p["env"] == environment(core), "pinned version")
        out = []
        jobs = panel.cases(p, j)
        print(base.stamp(), "BEGIN", h, j, len(jobs), core, flush=True)
        for x, s in jobs:
            out.append(
                base.instance(
                    ROOT,
                    h,
                    x["id"],
                    s,
                    *instance(src, x),
                    ARMS,
                    BUDGETS,
                    core,
                    runner=run,
                    quiet=True,
                )
            )
            print(base.stamp(), "TRIAL", len(out), "/", len(jobs), flush=True)
        print(
            base.stamp(),
            "DONE",
            j,
            base.seal(ROOT / f"done-{j}.json", dict(plan=h, items=out)),
            flush=True,
        )


def status():
    p, src, h = state()
    for j in range(len(p["cores"])):
        tasks = panel.cases(p, j)
        n = sum(
            f.name != "initial.json"
            for x, s in tasks
            for f in (ROOT / "raw" / x["id"] / str(s)).glob("*.json")
        )
        print(
            base.stamp(),
            j,
            n,
            "/",
            len(tasks) * len(ARMS),
            "done",
            (ROOT / f"done-{j}.json").exists(),
        )
    print("sealed", (ROOT / "frozen.json").exists())


def verify(h, x, s, core, rec, n, e):
    d = ROOT / "raw" / x["id"] / str(s)
    key = dict(id=x["id"], seed=s, core=core, graph=x["graph"], run_id=h, n=n, m=len(e))
    ini = d / "initial.json"
    first = load(ini)
    order = sorted(ARMS, key=lambda a: base.rng_seed("arm", x["id"], s, a))
    need(first["key"] == key and first["order"] == order, "initial settings")
    warm = restore(first["x"], n)
    need(first["v"] == objective(warm, e), "initial value")
    key.update(initial=digest(ini))
    need(
        rec == dict(hashes=rec["hashes"], **key) and set(rec["hashes"]) == set(ARMS),
        "complete",
    )
    table = {}
    for arm in ARMS:
        path = d / (arm + ".json")
        row = load(path)
        need(
            digest(path) == rec["hashes"][arm]
            and row["sha"] == value_digest(row["row"]),
            "seal",
        )
        need(
            row["key"] == dict(key, arm=arm, rng=base.rng_seed("search", x["id"], s)),
            "arm key",
        )
        table[arm] = checked(
            row["row"], e, warm, BUDGETS, first["warm_ms"], arm in BLOCK
        )
    return first, table


def trials(frozen):
    p, src, h = state()
    shards = {str(j): digest(ROOT / f"done-{j}.json") for j in range(len(p["cores"]))}
    if frozen:
        need(
            load(ROOT / "frozen.json") == dict(plan=h, shards=shards),
            "sealed phase required",
        )
    for j, core in enumerate(p["cores"]):
        done = load(ROOT / f"done-{j}.json")
        pairs = panel.cases(p, j)
        need(done["plan"] == h and len(done["items"]) == len(pairs), "complete shard")
        for (x, s), receipt in zip(pairs, done["items"]):
            n, e = instance(src, x)
            initial, arms = verify(h, x, s, core, receipt, n, e)
            yield x, s, core, e, initial, arms


def seal():
    with worker_lock(ROOT / "seal.lock"):
        p, _, h = state()
        shards = {
            str(j): digest(ROOT / f"done-{j}.json") for j in range(len(p["cores"]))
        }
        need(sum(1 for _ in trials(False)) == 72 * len(SEEDS), "coverage")
        need(
            all(digest(ROOT / f"done-{j}.json") == v for j, v in shards.items()),
            "shards changed",
        )
        print(
            base.stamp(),
            "FROZEN",
            base.seal(ROOT / "frozen.json", dict(plan=h, shards=shards)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "status", "seal"])
    p.add_argument("--cores", nargs="+", type=int)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.cores)
    elif a.action == "run":
        execute(a.shard)
    elif a.action == "status":
        status()
    else:
        seal()
