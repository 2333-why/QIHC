"""Time the same four controls, each from a cold graph and a checked initial solution."""

import random
from pathlib import Path
import numpy as np

from experiments.cut_orientation_v1.pilot import inputs, scale, SEED, LIMIT
from qihc.experiment_runtime.storage import worker_lock, load, digest, value_digest
from . import engine
from .engine import need

ID = "E005-1.150"
ROOT = scale.base.BASE / "results/E005-1.150_compact"


def measure(root, p, methods, cohort, run, check):
    key = scale.base.seal(root / "plan.json", p)
    files = {}
    results = []
    for tag, n, e in cohort:
        order = list(methods)
        random.Random(scale.base.rng_seed(p["id"], "order", tag)).shuffle(order)
        cores = set()
        for pos, k in enumerate(order):
            dest = root / (tag + "-" + k + ".json")
            nonce = value_digest([key, tag, k, pos])
            if not dest.exists():
                trial = run(n, e, p["seed"], k, p["limit"])
                scale.base.seal(
                    dest, dict(nonce=nonce, result=trial, hash=value_digest(trial))
                )
            stored = load(dest)
            r = stored["result"]
            need(
                stored["nonce"] == nonce
                and stored["hash"] == value_digest(r)
                and r["seed"] == p["seed"],
                "identity",
            )
            check(r, n, e, k, p["limit"])
            files[dest.name] = digest(dest)
            a = r["stats"]
            cores.add(
                tuple(
                    a[i]
                    for i in (
                        "warm",
                        "core_vertices",
                        "core_edges",
                        "scale",
                        "offset",
                        "decoded_warm",
                    )
                )
            )
            results.append(
                dict(
                    graph=tag,
                    arm=k,
                    n=n,
                    m=len(e),
                    order=pos,
                    cut=a["value"],
                    rate=100.0 * a["value"] / len(e),
                    active=a["core_vertices"],
                    sweeps=a["visits"] / (8 * max(1, a["core_vertices"])),
                    last=a["last_ms"],
                    elapsed=a["elapsed_ms"],
                    late=a["late"],
                )
            )
        need(len(cores) == 1, "initialization")
        print(scale.base.stamp(), "TIMED", tag, flush=True)
    print("FROZEN", scale.base.seal(root / "frozen.json", dict(plan=key, files=files)))
    means = {
        name: float(np.mean([r["rate"] for r in results if r["arm"] == name]))
        for name in methods
    }
    print("RESULTS", means)
    print(
        "REPORT",
        scale.base.seal(
            root / "report.json", dict(plan=key, means=means, rows=results)
        ),
    )


def main():
    with worker_lock(ROOT / "worker.lock"):
        env = scale.setup(8)
        graphs = list(inputs())
        need(len(graphs) == len({k for k, n, e in graphs}) == 12, "cohort")
        plan = dict(
            id=ID,
            env=env,
            binary=engine.build.check(),
            code=digest(Path(__file__)),
            limit=LIMIT,
            seed=SEED,
            methods=list(engine.CODES),
            hashes={name: scale.base.filekey(e) for name, n, e in graphs},
        )
        measure(ROOT, plan, engine.CODES, graphs, engine.run, engine.check)


if __name__ == "__main__":
    main()
