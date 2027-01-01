"""Development only. Use the previous twelve disjoint templates at the deployment scale."""

from pathlib import Path
import random
import numpy as np

from experiments.cut_profile_v1 import pilot as previous
from experiments.chain_scale_v1 import study as scale
from . import engine
from .engine import need
from qihc.experiment_runtime.storage import load, digest, value_digest, worker_lock

ID = "E005-1.149"
ROOT = scale.base.BASE / "results/E005-1.149_orientation"
K = 4096
LIMIT = 500
SEED = 3503


def inputs():
    # Previous.develop also performs exact isomorphism checks against the evaluation panel.
    for name, _, _ in previous.develop():
        prefix, n, d, q = name.rsplit("-", 3)
        need(prefix == previous.TAG, "development graph")
        n, d, q = int(n), int(d), int(q)
        g = previous.design.draw(n, d, 0, q)
        v = dict(n=n, edges=[[i, j, 1] for i, j in g["edges"]])
        yield name, n * K, previous.cluster(name, v, n, K)


def evaluate(root, env, methods, cohort, study, seed, ms):
    plan = dict(
        id=study,
        environment=env,
        arms=list(methods),
        budget=ms,
        seed=seed,
        hashes={tag: scale.base.filekey(e) for tag, n, e in cohort},
    )
    h = scale.base.seal(root / "plan.json", plan)
    checks = {}
    rows = []
    for tag, n, e in cohort:
        sweep = list(methods)
        random.Random(scale.base.rng_seed(study, "order", tag)).shuffle(sweep)
        common = set()
        for arm in sweep:
            out = root / (tag + "-" + arm + ".json")
            nonce = value_digest([h, tag, arm])
            if out.is_file():
                data = load(out)
                r = data["answer"]
                need(
                    data["nonce"] == nonce and data["checksum"] == value_digest(r),
                    "resume",
                )
            else:
                r = engine.run(n, e, seed, arm, ms)
                scale.base.seal(
                    out, dict(nonce=nonce, answer=r, checksum=value_digest(r))
                )
            engine.check(r, n, e, arm, ms)
            need(r["seed"] == seed, "seed")
            checks[out.name] = digest(out)
            a = r["stats"]
            common.add(
                tuple(
                    a[k]
                    for k in (
                        "warm",
                        "core_vertices",
                        "core_edges",
                        "offset",
                        "scale",
                        "decoded_warm",
                    )
                )
            )
            rows.append(
                dict(
                    id=tag,
                    method=arm,
                    n=n,
                    m=len(e),
                    cut=a["value"],
                    score=float(100 * a["value"] / len(e)),
                    visits=a["visits"],
                    time=a["last_ms"],
                    elapsed=a["elapsed_ms"],
                    late=a["late"],
                    remaining=a["core_vertices"],
                )
            )
        need(len(common) == 1, "matched preconditions")
        print(scale.base.stamp(), "TIMED", tag, flush=True)
    print("FROZEN", scale.base.seal(root / "sealed.json", dict(plan=h, files=checks)))
    means = {
        a: float(np.mean([v["score"] for v in rows if v["method"] == a]))
        for a in methods
    }
    print("RESULTS", means)
    print(
        "REPORT",
        scale.base.seal(root / "report.json", dict(plan=h, means=means, rows=rows)),
    )


def main():
    with worker_lock(ROOT / "worker.lock"):
        env = scale.setup(8)
        env["orientation"] = engine.build.check()
        env["pilot"] = digest(Path(__file__))
        cohort = list(inputs())
        need(len(cohort) == 12 and len({x[0] for x in cohort}) == 12, "templates")
        evaluate(ROOT, env, engine.CODES, cohort, ID, SEED, LIMIT)


if __name__ == "__main__":
    main()
