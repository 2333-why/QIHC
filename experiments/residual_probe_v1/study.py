"""Paired feedback comparison. Load only frozen writer outputs before scoring."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import os
import platform
from pathlib import Path

import numpy as np

from qihc.experiment_runtime.storage import (
    digest,
    worker_lock,
    load,
    value_digest,
)
from experiments.anonymous_program_v1 import study as anon
from experiments.anonymous_program_v1.study import (
    require,
    sealed,
    SEEDS,
    COUNT,
    numerical,
    restore,
)
from . import kernel

ROOT = Path(os.environ.get("QIHC_BASE", ".")) / "results/E005-1.166_probes"
PLAN = ROOT / "plan.json"
FROZEN = ROOT / "frozen.json"
CACHE = ROOT / "runs"
ARMS = ("rows", "unit", "random")


def plan():
    prior, raw = anon.plan()
    require(prior["count"] == COUNT and tuple(prior["seeds"]) == SEEDS, "source")
    code = dict(prior["code"])
    for name in (
        __file__,
        kernel.__file__,
        kernel.corners.__code__.co_filename,
        kernel.independent.__code__.co_filename,
        kernel.objective_scale.__code__.co_filename,
    ):
        p = Path(name)
        code[p.parent.name + "/" + p.name] = digest(p)
    return dict(
        source=prior,
        arms=list(ARMS),
        code=code,
        writer="fresh",
        chains=kernel.CHAINS,
        budget=kernel.BUDGET * kernel.CHAINS,
        numpy=np.__version__,
        python=platform.python_version(),
    ), [m[0] for m in raw]


def run_seed(m, i, s):
    if m is None:
        return dict(
            seed=s, status="missing", choices=[None] * 3, cost=None, signature=None
        )
    rng = np.random.default_rng([165, i, s])
    order = rng.permutation(len(m["variables"])).tolist()
    a = numerical(m, order, rng)
    choices, cost, status = kernel.search(a, s)
    return dict(
        seed=s,
        status=status,
        choices=restore(m, a, order, choices),
        cost=cost,
        signature=value_digest(a),
    )


def one(task):
    binding, i, m = task
    target = CACHE / f"{i:03}.json"
    key = value_digest([binding, i, m])
    if target.exists():
        r = load(target)
        require(r["key"] == key and len(r["data"]) == len(SEEDS), "old run")
        require(value_digest(r["data"]) == r["check"], "run digest")
        return i, digest(target)
    data = [run_seed(m, i, s) for s in SEEDS]
    sealed(target, dict(key=key, check=value_digest(data), data=data))
    return i, digest(target)


def run(workers):
    require(1 <= workers <= 16, "workers")
    with worker_lock(ROOT / "run.lock"):
        settings, bank = plan()
        binding = sealed(PLAN, settings)
        print("PLAN", binding, flush=True)
        hashes = []
        with ProcessPoolExecutor(workers) as pool:
            for i, h in pool.map(one, [(binding, i, m) for i, m in enumerate(bank)]):
                require(i == len(hashes), "slot")
                hashes.append(h)
                if len(hashes) % 24 == 0:
                    print("FROZEN", len(hashes), COUNT, flush=True)
        require(len(hashes) == COUNT, "panel")
        print("DONE", sealed(FROZEN, dict(plan=binding, hashes=hashes)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("status", "run"))
    parser.add_argument("--workers", type=int, default=6)
    a = parser.parse_args()
    if a.action == "run":
        run(a.workers)
    else:
        print("CACHED", len(list(CACHE.glob("*.json"))), COUNT, FROZEN.exists())
