"""Engineering check on non-evaluation graphs. Records are isolated from the paired study."""

import os
from pathlib import Path
import random
import sys

import networkx as nx
import numpy as np
from experiments.chain_test_v1 import design
from experiments.scale_cut_v1 import study as base
from experiments.scale_transfer_v1 import graphs
from qihc.experiment_runtime.storage import load, digest, worker_lock, value_digest
from .engine import check, run, ARMS, need, library, build

ROOT = base.BASE / "results/E005-1.144_profile"
CHAIN = Path(os.environ.get("QIHC_CHAIN", base.BASE / "results/E005-1.143_chain"))
GRAPH_SHA = "e201db228a906370a951801ee1f1d1ba663a246b6b3335556b26d0ef4ad40e2d"
TAG = "E005-1.144"
SEED = 3101
K = 2048
LIMIT = 125


def cluster(name, template, n, k):
    count, a = graphs.lift(name, template, k)
    need(count == n * k, "vertices")
    v = np.random.default_rng(base.rng_seed("relabel", name, k)).permutation(count)
    a[:, :2] = np.sort(v[a[:, :2]], axis=1)
    return np.ascontiguousarray(a[np.lexsort((a[:, 1], a[:, 0]))])


def develop():
    source = CHAIN / "graphs.json"
    need(digest(source) == GRAPH_SHA, "prior panel")
    seen = load(source)

    def graph(g):
        x = nx.Graph()
        x.add_nodes_from(range(g["n"]))
        x.add_edges_from(g["edges"])
        return x

    prior = [graph(g) for g in seen.values()]
    for n in (15, 21, 27):
        for d in range(2):
            for q in (114400, 114401):
                g = design.draw(n, d, 0, q)
                x = graph(g)
                need(
                    not any(nx.is_isomorphic(x, y) for y in prior if len(x) == len(y)),
                    "pilot overlap",
                )
                prior.append(x)
                name = f"{TAG}-{n}-{d}-{q}"
                data = dict(n=n, edges=[[i, j, 1] for i, j in g["edges"]])
                yield name, n * K, cluster(name, data, n, K)


def setup(core):
    library()
    v = base.setup(core)
    v.update(profile=build.check(), source=build.fingerprint())
    return v


def main(core=8):
    with worker_lock(ROOT / "worker.lock"):
        env = setup(core)
        cohort = list(develop())
        plan = dict(
            tag=TAG,
            env=env,
            budget=LIMIT,
            arms=list(ARMS),
            seed=SEED,
            hashes={k: base.filekey(e) for k, n, e in cohort},
        )
        man = base.seal(ROOT / "plan.json", plan)
        hashes = {}
        for k, n, e in cohort:
            methods = list(ARMS)
            random.Random(base.rng_seed("order", k)).shuffle(methods)
            for arm in methods:
                stem = k + "-" + arm
                file = ROOT / (stem + ".json")
                if file.is_file():
                    entry = load(file)
                    need(
                        entry["binding"] == man
                        and entry["key"] == stem
                        and value_digest(entry["run"]) == entry["checksum"],
                        "resume",
                    )
                    check(entry["run"], n, e, arm, LIMIT)
                    hashes[stem] = digest(file)
                else:
                    r = run(n, e, SEED, arm, LIMIT)
                    hashes[stem] = base.seal(
                        file,
                        dict(binding=man, key=stem, run=r, checksum=value_digest(r)),
                    )
            print("TIMED", k, flush=True)
        print(
            "SEALED", base.seal(ROOT / "sealed.json", dict(binding=man, hashes=hashes))
        )
        summary = {}
        for arm in ARMS:
            stats = []
            for k, n, e in cohort:
                a = load(ROOT / (k + "-" + arm + ".json"))["run"]
                check(a, n, e, arm, LIMIT)
                s = a["stats"]
                stats.append(
                    dict(
                        cut=s["value"] * 100 / len(e),
                        fraction=s["core_vertices"] / n,
                        pre=s["ready_ms"],
                        elapsed=s["elapsed_ms"],
                        late=s["late"],
                        reduced_start=100 * s["decoded_warm"] / len(e),
                        work=s["visits"],
                    )
                )
            summary[arm] = {q: float(np.mean([s[q] for s in stats])) for q in stats[0]}
            print(arm, {k: round(v, 5) for k, v in summary[arm].items()})
        print("SUMMARY", base.seal(ROOT / "report.json", summary))


if __name__ == "__main__":
    main()
