"""Disjoint public development runs for component readout."""

import argparse, os
import numpy as np
from qihc.experiment_runtime.storage import digest, worker_lock, load
from experiments.scale_cut_v1 import study as ref
from experiments.scale_cut_v1.engines import restore, objective, need
from .engines import compiled, run, checked, POOL
from .build import HERE, LIB, fingerprint

ARMS = ("heat", "metro", "sa", "tabu", "burer", *POOL)
FOLDER = ref.BASE / "results/E005-1.138_cut_pool_dev"


def setup(core):
    x = ref.setup(core)
    compiled()
    x.update(
        pool=digest(LIB),
        combined=fingerprint(),
        observer={f.name: digest(f) for f in sorted(HERE.glob("*.py"))},
    )
    return x


def dev(core):
    with worker_lock(FOLDER / "dev.lock"):
        plan = dict(
            env=setup(core),
            arms=list(ARMS),
            graphs=list(ref.DEV),
            budgets=list(ref.BUDGETS),
            seeds=list(ref.SEEDS),
        )
        inputs = {g: ref.public(g) for g in ref.DEV}
        h = ref.seal(FOLDER / "plan.json", plan)
        print("START", ref.stamp(), h)
        results = [
            ref.instance(
                FOLDER,
                h,
                g,
                s,
                *inputs[g],
                ARMS,
                ref.BUDGETS,
                core,
                runner=run,
                quiet=True,
            )
            for s in ref.SEEDS
            for g in ref.DEV
        ]
        print(
            "DONE",
            ref.stamp(),
            ref.seal(FOLDER / "frozen.json", dict(plan=h, items=results)),
        )


def status():
    n = sum(p.name != "initial.json" for p in (FOLDER / "raw").glob("*/*/*.json"))
    print(
        ref.stamp(),
        n,
        "/",
        len(ref.DEV) * len(ARMS) * len(ref.SEEDS),
        (FOLDER / "frozen.json").exists(),
    )


def report():
    p = load(FOLDER / "frozen.json")
    need(p["plan"] == digest(FOLDER / "plan.json"), "plan")
    rows = []
    for i in p["items"]:
        g, s = i["id"], i["seed"]
        n, e = ref.public(g)
        need(i["graph"] == ref.filekey(e), "graph")
        d = FOLDER / "raw" / g / str(s)
        need(
            i["initial"] == digest(d / "initial.json")
            and set(i["hashes"]) == set(ARMS),
            "measurement manifest",
        )
        ini = load(d / "initial.json")
        warm = restore(ini["x"], n)
        need(objective(warm, e) == ini["v"], "warm")
        for a in ARMS:
            f = d / (a + ".json")
            need(digest(f) == i["hashes"][a], "source")
            x = load(f)
            need(x["key"]["arm"] == a and x["key"]["run_id"] == p["plan"], "arm")
            r = checked(x["row"], e, warm, ref.BUDGETS, ini["warm_ms"])
            v = dict(
                graph=g, n=n, m=len(e), negative=int((e[:, 2] < 0).sum()), seed=s, arm=a
            )
            for k in (
                "visits",
                "merges",
                "joint_wins",
                "checkpoints",
                "setup_ms",
                "prep_ms",
                "solve_ms",
            ):
                if k in r:
                    v[k] = r[k]
            for k in ("search", "total", "sample", "pool", "base"):
                if k in r:
                    v[k] = [z["v"] for z in r[k]]
            rows.append(v)
    need(len(rows) == len(ref.DEV) * len(ref.SEEDS) * len(ARMS), "complete")
    for a in ARMS:
        grp = [r for r in rows if r["arm"] == a]

        def quality(k):
            return np.mean(
                [100 * (np.array(v[k]) + v["negative"]) / v["m"] for v in grp], axis=0
            )

        print(
            a,
            np.round(quality("search"), 4),
            np.round(quality("search") - quality("base"), 4) if a in POOL else "",
        )
    print(
        "REPORT",
        ref.seal(
            FOLDER / "report.json",
            dict(frozen=digest(FOLDER / "frozen.json"), rows=rows),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["dev", "status", "report"])
    p.add_argument(
        "--core",
        type=int,
        default=8 if os.name == "nt" else min(os.sched_getaffinity(0)),
    )
    a = p.parse_args()
    if a.action == "dev":
        dev(a.core)
    elif a.action == "status":
        status()
    else:
        report()
