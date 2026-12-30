"""Public development set. Each call reuses only verified, sealed measurements."""

import argparse
import datetime as dt
import platform
import sys
import os
from pathlib import Path
import json
import subprocess
from importlib import metadata
import time
import hashlib
import numpy as np
from qihc.experiment_runtime.storage import (
    digest,
    value_digest,
    worker_lock,
    load,
    save,
)
from .build import BASE, HERE, LIB, REV, fingerprint
from .engines import blob, restore, common, run, check, need, objective, NATIVE, kernel

DEV = ("G1", "G6", "G14", "G18", "G22", "G35", "G55", "G70", "G81")
ARMS = (
    "heat",
    "metro",
    "heat64",
    "restart",
    "sa",
    "tabu",
    "burer",
    "duarte",
    "cp",
    "cp_fast",
    "scip",
)
BUDGETS = (25, 100, 500, 2000)
SEEDS = (17,)
OUT = BASE / "results/E005-1.135_scale_dev"
LOC = dt.timezone(dt.timedelta(hours=8))


def stamp():
    return dt.datetime.now(LOC).isoformat(timespec="seconds")


def rng_seed(*args):
    x = "|".join(map(str, args))
    return (
        int.from_bytes(hashlib.sha256(x.encode()).digest()[:4], "little") & 2147483647
    )


def pin(core):
    if sys.platform == "win32":
        import psutil

        psutil.Process().cpu_affinity([core])
        bound = psutil.Process().cpu_affinity()
    else:
        os.sched_setaffinity(0, {core})
        bound = list(os.sched_getaffinity(0))
    need(bound == [core], "pin one logical core")


def source_id():
    git = lambda *args: subprocess.check_output(
        ["git", *args], cwd=HERE, text=True
    ).strip()
    return dict(
        head=git("rev-parse", "HEAD"),
        native=fingerprint(),
        binary=digest(LIB),
        files={i.name: digest(i) for i in sorted(HERE.glob("*.py"))},
    )


def setup(core, source=True):
    pin(core)
    kernel()
    cfg = dict(
        core=core,
        system=platform.platform(),
        processor=platform.processor(),
        python=sys.version,
        env=sys.prefix,
        packages={
            k: metadata.version(k) for k in ("ortools", "pyscipopt", "numpy", "scipy")
        },
        mqlib=REV,
    )
    if source:
        cfg.update(source_id())
    return cfg


def public(gid):
    from experiments.cut_readout_v1 import data as legacy
    from scipy.sparse import triu

    legacy.ROOT = (
        Path(os.environ.get("QIHC_DATA_ROOT", str(BASE))) / "data/cut-readout-v1/gset"
    )
    legacy.ROOT.mkdir(parents=True, exist_ok=True)
    if not (legacy.ROOT / gid).exists():
        legacy.fetch(gid)
    s = triu(legacy.graph(gid), k=1, format="coo")
    mat = np.ascontiguousarray(np.column_stack((s.row, s.col, s.data)), dtype=np.int32)
    return s.shape[0], mat


def seal(p, r):
    if p.exists():
        need(value_digest(load(p)) == value_digest(r), "different result for " + p.name)
    else:
        save(p, r)
    return digest(p)


def filekey(e):
    return hashlib.sha256(np.asarray(e, dtype="<i4").tobytes(order="C")).hexdigest()


def freeze(plan):
    if "cp" in plan or "cp_fast" in plan:
        from ortools.sat.python import cp_model
    if "scip" in plan:
        import pyscipopt


def instance(
    root, run_id, gid, seed, n, e, arms, budgets, core, runner=run, quiet=False
):
    fold = root / "raw" / gid / str(seed)
    key = dict(
        id=gid, seed=seed, graph=filekey(e), n=n, m=len(e), run_id=run_id, core=core
    )
    order = sorted(arms, key=lambda a: rng_seed("arm", gid, seed, a))
    p = fold / "initial.json"
    s = rng_seed("search", gid, seed)
    if p.exists():
        data = load(p)
        need(data["key"] == key and data["order"] == order, "warm plan")
        warm = restore(data["x"], n)
        t = data["warm_ms"]
        need(data["v"] == objective(warm, e), "warm value")
    else:
        warm, t = common(n, e, s)
        save(
            p, dict(key=key, order=order, warm_ms=t, x=blob(warm), v=objective(warm, e))
        )
    key = dict(key, initial=digest(p))
    answer = {}
    for a in order:
        f = fold / (a + ".json")
        h = dict(key, arm=a, rng=s)
        if f.exists():
            item = load(f)
            need(
                item["key"] == h and item["sha"] == value_digest(item["row"]),
                "corrupt " + a,
            )
            result = check(item["row"], e, warm, budgets, t)
        else:
            before = stamp()
            result = runner(a, e, warm, s, budgets, t)
            save(
                f,
                dict(
                    key=h,
                    began=before,
                    ended=stamp(),
                    sha=value_digest(result),
                    row=result,
                ),
            )
            print(
                stamp(),
                gid,
                seed,
                a,
                "saved" if quiet else " ".join(str(x["v"]) for x in result["search"]),
                "ms",
                round(result["prep_ms"], 2),
                round(result["solve_ms"], 2),
                flush=True,
            )
        answer[a] = digest(f)
    return dict(hashes=answer, **key)


def dev(core):
    with worker_lock(OUT / "dev.lock"):
        params = dict(
            env=setup(core),
            arms=list(ARMS),
            graphs=list(DEV),
            budgets=list(BUDGETS),
            seeds=list(SEEDS),
        )
        freeze(ARMS)
        runid = seal(OUT / "plan.json", params)
        # Validation of all nine inputs precedes the first measurement.
        graphs = {g: public(g) for g in DEV}
        print("BEGIN", stamp(), runid, flush=True)
        results = [
            instance(OUT, runid, g, s, *graphs[g], ARMS, BUDGETS, core)
            for s in SEEDS
            for g in DEV
        ]
        print(
            "DONE",
            stamp(),
            seal(OUT / "frozen.json", dict(plan=runid, items=results)),
            flush=True,
        )


def status():
    files = list((OUT / "raw").glob("*/*/*.json"))
    tot = len(DEV) * len(SEEDS) * len(ARMS)
    print(
        stamp(),
        sum(p.name != "initial.json" for p in files),
        "/",
        tot,
        (OUT / "frozen.json").exists(),
    )


def report():
    p = load(OUT / "frozen.json")
    need(p["plan"] == digest(OUT / "plan.json"), "source plan")
    rows = []
    for z in p["items"]:
        g = z["id"]
        n, e = public(g)
        need(z["graph"] == filekey(e), "source graph")
        d = OUT / "raw" / g / str(z["seed"])
        need(digest(d / "initial.json") == z["initial"], "start digest")
        ini = load(d / "initial.json")
        warm = restore(ini["x"], n)
        for a, h in z["hashes"].items():
            f = d / (a + ".json")
            need(digest(f) == h, "result digest")
            r = check(load(f)["row"], e, warm, BUDGETS, ini["warm_ms"])
            neg = int((e[:, 2] < 0).sum())
            item = dict(
                id=g,
                n=n,
                m=len(e),
                negative=neg,
                seed=z["seed"],
                arm=a,
                initial=ini["v"],
                prep_ms=r["prep_ms"],
                solve_ms=r["solve_ms"],
                proved=r["certified"],
                visits=r.get("visits", 0),
                updates=r["updates"],
            )
            for k in ("search", "total", "sample"):
                if k in r:
                    item[k] = [v["v"] for v in r[k]]
            rows.append(item)
    for a in ARMS:
        u = [r for r in rows if r["arm"] == a]
        z = np.mean(
            [100 * (np.array(r["search"]) + r["negative"]) / r["m"] for r in u], 0
        )
        print(a, np.round(z, 3), int(np.median([r["prep_ms"] for r in u])))
    print(
        "REPORT",
        seal(OUT / "report.json", dict(frozen=digest(OUT / "frozen.json"), rows=rows)),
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
