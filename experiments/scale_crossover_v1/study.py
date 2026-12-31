"""Fix a new grid sample and seal all eight conditions before comparison."""

import argparse
from functools import lru_cache

from qihc.experiment_runtime.storage import digest, value_digest, load, worker_lock
from experiments.scale_cut_v1 import study as base
from experiments.scale_cut_v1.engines import need, restore, objective
from experiments.scale_topology_v1.study import setup as original_setup
from experiments.scale_topology_v1.graphs import N, M, descriptor, construct
from .build import HERE, LIB, fingerprint
from .engines import ARMS, checked, library, run

ROOT = base.BASE / "results/E005-1.142_matched_crossover"
GRAPHS = tuple(f"q{i:03}" for i in range(33, 65))
SEEDS = (701, 809, 907)
CAPS = (2000,)
CONTRASTS = {
    "replication": ("joined", "cyclic_metro"),
    "transfer": ("cyclic_metro_joined", "cyclic_metro"),
    "equal_readout": ("joined", "cyclic_metro_joined"),
    "heat_order": ("joined", "cyclic_heat_joined"),
    "metro_order": ("metro_joined", "cyclic_metro_joined"),
}


def setup(core):
    env = original_setup(core)
    library()
    env.update(
        extension=digest(LIB),
        compiler_inputs=fingerprint(),
        crossover={p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
    )
    return env


@lru_cache(maxsize=32)
def grid(name):
    need(name in GRAPHS, "grid id")
    e = construct(*descriptor(name), "grid")
    need(e.shape == (M, 3), "edges")
    return e


def protocol():
    return dict(
        graphs=list(GRAPHS),
        seeds=list(SEEDS),
        arms=list(ARMS),
        budgets=list(CAPS),
        clock="inclusive",
        tests=[[k, *v] for k, v in CONTRASTS.items()],
        n=N,
        m=M,
    )


def prepare(cores):
    need(cores and len(cores) == len(set(cores)), "core list")
    with worker_lock(ROOT / "prepare.lock"):
        env = setup(cores[0])
        p = dict(**protocol(), env=env, cores=list(cores))
        p["hashes"] = {name: base.filekey(grid(name)) for name in GRAPHS}
        need(len(set(p["hashes"].values())) == len(GRAPHS), "distinct inputs")
        print(base.stamp(), "PREPARED", base.seal(ROOT / "plan.json", p))


def plan():
    p = load(ROOT / "plan.json")
    need(all(p[k] == v for k, v in protocol().items()), "changed design")
    return p, digest(ROOT / "plan.json")


def jobs(p, j):
    names = sorted(GRAPHS, key=lambda t: base.rng_seed("assign", t))
    items = [(t, s) for t in names[j :: len(p["cores"])] for s in SEEDS]
    return sorted(items, key=lambda ts: base.rng_seed("crossover", *ts))


def execute(j):
    p, h = plan()
    need(0 <= j < len(p["cores"]), "shard")
    with worker_lock(ROOT / f"worker-{j}.lock"):
        core = p["cores"][j]
        need(setup(core) == p["env"], "frozen environment")
        receipts = []
        items = jobs(p, j)
        print(base.stamp(), "BEGIN", h, j, core, len(items), flush=True)
        for t, s in items:
            e = grid(t)
            need(base.filekey(e) == p["hashes"][t], "input mismatch")
            receipts.append(
                base.instance(
                    ROOT, h, t, s, N, e, ARMS, CAPS, core, runner=run, quiet=True
                )
            )
            print(base.stamp(), "TRIAL", len(receipts), "/", len(items), flush=True)
        done = base.seal(ROOT / f"done-{j}.json", dict(plan=h, items=receipts))
        print(base.stamp(), "DONE", j, done, flush=True)


def status():
    p, _ = plan()
    for j in range(len(p["cores"])):
        paths = [ROOT / "raw" / t / str(s) for t, s in jobs(p, j)]
        count = sum(
            path.joinpath(a + ".json").is_file() for path in paths for a in ARMS
        )
        print(
            base.stamp(),
            j,
            count,
            "/",
            len(paths) * len(ARMS),
            "done",
            (ROOT / f"done-{j}.json").exists(),
        )
    print("sealed", (ROOT / "frozen.json").exists())


def signatures(p, h):
    return dict(
        plan=h, shards=[digest(ROOT / f"done-{j}.json") for j in range(len(p["cores"]))]
    )


def trials(locked=True):
    p, h = plan()
    if locked:
        need(load(ROOT / "frozen.json") == signatures(p, h), "seal")
    for j, core in enumerate(p["cores"]):
        part = load(ROOT / f"done-{j}.json")
        need(part["plan"] == h, "wrong plan")
        for (t, s), receipt in zip(jobs(p, j), part["items"], strict=True):
            e = grid(t)
            need(base.filekey(e) == p["hashes"][t], "wrong input")
            key = dict(
                id=t, seed=s, graph=p["hashes"][t], n=N, m=M, run_id=h, core=core
            )
            folder = ROOT / "raw" / t / str(s)
            first = load(folder / "initial.json")
            order = sorted(ARMS, key=lambda a: base.rng_seed("arm", t, s, a))
            need(first["key"] == key and first["order"] == order, "initial")
            warm = restore(first["x"], N)
            need(objective(warm, e) == first["v"], "warm score")
            key["initial"] = digest(folder / "initial.json")
            sums = receipt["hashes"]
            need(
                set(sums) == set(ARMS) and receipt == dict(key, hashes=sums), "receipt"
            )
            records = {}
            for a in ARMS:
                file = folder / (a + ".json")
                data = load(file)
                need(
                    data["key"] == dict(key, arm=a, rng=base.rng_seed("search", t, s)),
                    "settings",
                )
                need(
                    digest(file) == sums[a]
                    and data["sha"] == value_digest(data["row"]),
                    "file integrity",
                )
                records[a] = checked(a, data["row"], e, warm, CAPS, first["warm_ms"])
            yield t, s, core, e, first, records


def seal():
    with worker_lock(ROOT / "seal.lock"):
        p, h = plan()
        a = signatures(p, h)
        need(sum(1 for _ in trials(False)) == len(GRAPHS) * len(SEEDS), "coverage")
        need(a == signatures(p, h), "changed receipts")
        print(base.stamp(), "SEALED", base.seal(ROOT / "frozen.json", a))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "run", "status", "seal"])
    cli.add_argument("--cores", nargs="+", type=int)
    cli.add_argument("--shard", type=int, default=0)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.cores)
    elif args.action == "run":
        execute(args.shard)
    elif args.action == "seal":
        seal()
    else:
        status()
