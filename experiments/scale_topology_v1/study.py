"""Lock the full signed graph pairs before any comparison is timed."""

import argparse
from functools import lru_cache
from qihc.experiment_runtime.storage import digest, load, value_digest, worker_lock
from experiments.scale_cut_v1 import study as base
from experiments.scale_cut_v1.engines import objective, restore, need
from experiments.scale_matched_v1 import build as site
from .graphs import N, M, PAIRS, KINDS, pair
from .engines import ARMS, compiled, run, checked
from .build import HERE, LIB, fingerprint

ROOT = base.BASE / "results/E005-1.140_signed_topology"
BUDGETS = (100, 500, 2000)
SEEDS = (401, 503, 607)
TESTS = (
    "grid_heat",
    "grid_best9",
    "interaction",
    "grid_fixed_side",
    "grid_metro_joined",
    "grid_sa_joined",
    "shuffle_heat",
)


def setup(core):
    x = base.setup(core)
    x.pop("core")
    compiled()
    x.update(
        matched=digest(site.LIB),
        coupled=digest(LIB),
        fingerprint=fingerprint(),
        sources={f.name: digest(f) for f in sorted(HERE.glob("*.py"))},
    )
    return x


def protocol():
    return dict(
        pairs=list(PAIRS),
        kinds=list(KINDS),
        seeds=list(SEEDS),
        arms=list(ARMS),
        n=N,
        m=M,
        budgets=list(BUDGETS),
        clock="inclusive",
        primary_ms=2000,
        tests=list(TESTS),
    )


def prepare(cores, preflight=None):
    need(cores and len(set(cores)) == len(cores), "cores")
    with worker_lock(ROOT / "prepare.lock"):
        env = setup(preflight if preflight is not None else cores[0])
        items = {}
        for i, t in enumerate(sorted(PAIRS, key=lambda k: base.rng_seed("assign", k))):
            x, counts = pair(t)
            items[t] = dict(
                shard=i % len(cores),
                squares=counts,
                negative=int((x["grid"][:, 2] < 0).sum()),
                hashes={k: base.filekey(e) for k, e in x.items()},
            )
        h = base.seal(
            ROOT / "plan.json",
            dict(**protocol(), cores=list(cores), items=items, env=env),
        )
        print(base.stamp(), "PREPARED", h)


def plan():
    p = load(ROOT / "plan.json")
    need(all(p[k] == v for k, v in protocol().items()), "protocol")
    need(set(p["items"]) == set(PAIRS), "population")
    need(
        all(0 <= q["shard"] < len(p["cores"]) for q in p["items"].values()),
        "assignment",
    )
    return p, digest(ROOT / "plan.json")


def jobs(p, j):
    cases = [
        (t, k, s)
        for t, q in p["items"].items()
        if q["shard"] == j
        for s in SEEDS
        for k in KINDS
    ]
    return sorted(cases, key=lambda x: base.rng_seed("topology", *x))


def inputs(p):
    @lru_cache(maxsize=32)
    def get(t):
        xs, count = pair(t)
        q = p["items"][t]
        need(count == q["squares"], "cycle counts")
        for kind, e in xs.items():
            need(
                base.filekey(e) == q["hashes"][kind]
                and int((e[:, 2] < 0).sum()) == q["negative"],
                "graph mismatch",
            )
        return xs

    return get


def execute(j):
    p, h = plan()
    need(0 <= j < len(p["cores"]), "unknown shard")
    core = p["cores"][j]
    with worker_lock(ROOT / f"worker-{j}.lock"):
        need(setup(core) == p["env"], "restore pinned code and environment")
        get = inputs(p)
        todo = jobs(p, j)
        print(base.stamp(), "BEGIN", h, j, len(todo), core, flush=True)
        done = []
        for t, k, s in todo:
            print(base.stamp(), k, t, s, flush=True)
            item = base.instance(
                ROOT / k,
                h,
                t,
                s,
                N,
                get(t)[k],
                ARMS,
                BUDGETS,
                core,
                runner=run,
                quiet=True,
            )
            done.append(dict(kind=k, receipt=item))
            print(base.stamp(), "TRIAL", len(done), "/", len(todo), flush=True)
        print(
            base.stamp(),
            "DONE",
            j,
            base.seal(ROOT / f"done-{j}.json", dict(plan=h, items=done)),
            flush=True,
        )


def status():
    p, h = plan()
    for j in range(len(p["cores"])):
        tasks = jobs(p, j)
        saved = sum(
            f.name != "initial.json"
            for t, k, s in tasks
            for f in (ROOT / k / "raw" / t / str(s)).glob("*.json")
        )
        print(
            base.stamp(),
            j,
            saved,
            "/",
            len(tasks) * len(ARMS),
            "done",
            (ROOT / f"done-{j}.json").exists(),
        )
    print("sealed", (ROOT / "frozen.json").exists())


def verify(h, t, k, s, core, e, receipt):
    path = ROOT / k / "raw" / t / str(s)
    key = dict(id=t, seed=s, core=core, n=N, m=M, run_id=h, graph=base.filekey(e))
    first = load(path / "initial.json")
    order = sorted(ARMS, key=lambda a: base.rng_seed("arm", t, s, a))
    need(first["key"] == key and first["order"] == order, "initial settings")
    warm = restore(first["x"], N)
    need(objective(warm, e) == first["v"], "initial value")
    key.update(initial=digest(path / "initial.json"))
    hashes = receipt["hashes"]
    need(receipt == dict(hashes=hashes, **key) and set(hashes) == set(ARMS), "all arms")
    arms = {}
    for a in ARMS:
        f = path / (a + ".json")
        rec = load(f)
        need(
            digest(f) == hashes[a] and value_digest(rec["row"]) == rec["sha"], "receipt"
        )
        need(
            rec["key"] == dict(key, arm=a, rng=base.rng_seed("search", t, s)),
            "settings",
        )
        arms[a] = checked(a, rec["row"], e, warm, BUDGETS, first["warm_ms"])
    return first, arms


def signatures(p):
    return {str(j): digest(ROOT / f"done-{j}.json") for j in range(len(p["cores"]))}


def trials(locked=True):
    p, h = plan()
    if locked:
        need(load(ROOT / "frozen.json") == dict(plan=h, shards=signatures(p)), "seal")
    get = inputs(p)
    for j, core in enumerate(p["cores"]):
        done = load(ROOT / f"done-{j}.json")
        need(done["plan"] == h, "wrong plan")
        for (t, k, s), item in zip(jobs(p, j), done["items"], strict=True):
            need(item["kind"] == k, "topology")
            first, arms = verify(h, t, k, s, core, get(t)[k], item["receipt"])
            yield t, k, s, core, p["items"][t], first, arms


def seal():
    with worker_lock(ROOT / "seal.lock"):
        p, h = plan()
        sig = signatures(p)
        need(
            sum(1 for _ in trials(False)) == len(PAIRS) * len(KINDS) * len(SEEDS),
            "all tasks",
        )
        need(sig == signatures(p), "receipts changed")
        print(
            base.stamp(),
            "SEALED",
            base.seal(ROOT / "frozen.json", dict(plan=h, shards=sig)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "run", "status", "seal"])
    p.add_argument("--cores", type=int, nargs="+")
    p.add_argument("--preflight-core", type=int)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.cores, a.preflight_core)
    elif a.action == "run":
        execute(a.shard)
    elif a.action == "status":
        status()
    else:
        seal()
