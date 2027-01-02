"""Generate and freeze decisions before opening any reference or label file."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import io
import json
import os
import platform
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from qihc.generic.bounded import objective, violations
from qihc.experiment_runtime.storage import (
    digest,
    worker_lock,
    load,
    value_digest,
    save,
)
from experiments.blind_transfer_v1.replay import sealed
from . import kernel

ROOT = Path(os.environ.get("QIHC_BASE", ".")) / "results/E005-1.165_anonymous"
PLAN = ROOT / "plan.json"
FROZEN = ROOT / "frozen.json"
CACHE = ROOT / "runs"
SOURCE = "1d6baed5fd2619d552389ef7b126befa32690ae6314594c756861bd40fffa834"
STAGES = ("fresh", "sft")
SEEDS = tuple(range(4101, 4117))
ARMS = ("guided", "local", "samples", "sft")
COUNT = 432


def require(b, msg):
    if not b:
        raise ValueError(msg)


def numerical(m, p, rng):
    n = len(p)
    require(sorted(p) == list(range(n)) and not m["logic"], "permutation")
    require(
        len(m["variables"]) == n
        and all((v["lower"], v["upper"]) == (0, 1) for v in m["variables"]),
        "binary",
    )

    def order(row):
        require(len(row) == n, "length")
        return tuple(row[i] for i in p)

    inverse = np.argsort(p).tolist()
    obj = m["objective"]
    q = [(*sorted((inverse[i], inverse[j])), w) for i, j, w in obj["quadratic"]]
    rows = [(order(row["a"]), row["op"], row["rhs"]) for row in m["constraints"]]
    rng.shuffle(q)
    rng.shuffle(rows)
    a = kernel.Program(obj["sense"], order(obj["linear"]), tuple(q), tuple(rows))
    require(
        a.sense in ("min", "max") and all(r[1] in ("le", "ge", "eq") for r in a.rows),
        "operators",
    )
    return a


def restore(m, a, p, returns):
    """Check the permutation against the original emitted program at every return."""
    x = np.asarray(returns)
    require(x.shape == (len(returns), len(p)) and np.all((x == 0) | (x == 1)), "bits")
    y = np.empty_like(x)
    y[:, p] = x
    z = kernel.spec(a)
    require(np.array_equal(objective(m, y), objective(z, x)), "objective")
    left = np.sort(violations(m, y), axis=1)
    right = np.sort(violations(z, x), axis=1)
    require(np.array_equal(left, right), "residuals")
    return [sum(int(b) << i for i, b in enumerate(bits)) for bits in y]


def training_inputs(path):
    require(digest(path) == SOURCE, "archive")
    table = {k: {} for k in STAGES}
    with ZipFile(path) as z:
        with z.open("new_programs.csv") as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf8")):
                if row["stage"] in table:
                    group = table[row["stage"]]
                    require(row["id"] not in group, "duplicate")
                    group[row["id"]] = json.loads(row["draft"])
    ids = sorted(table["fresh"])
    require(len(ids) == COUNT and sorted(table["sft"]) == ids, "coverage")
    out = [tuple(table[k][i] for k in STAGES) for i in ids]
    require([sum(m[j] is None for m in out) for j in (0, 1)] == [5, 6], "parse totals")
    return ids, out


def plan():
    ids, raw = training_inputs(Path(os.environ["QIHC_SECONDARY"]))
    versions = {}
    for module in (
        __file__,
        kernel.__file__,
        kernel.prefix.__code__.co_filename,
        kernel.heat.__code__.co_filename,
        kernel.factors.__code__.co_filename,
        objective.__code__.co_filename,
    ):
        p = Path(module)
        versions[p.parent.name + "/" + p.name] = digest(p)
    meta = dict(
        source=SOURCE,
        count=COUNT,
        stages=list(STAGES),
        seeds=list(SEEDS),
        arms=list(ARMS),
        budget=1792,
        code=versions,
        identifiers=value_digest(ids),
        raw=value_digest(raw),
        numpy=np.__version__,
        python=platform.python_version(),
    )
    return meta, raw


def one(task):
    binding, i, programs = task
    target = CACHE / f"{i:03}.json"
    key = value_digest([binding, i, programs])
    if target.exists():
        r = load(target)
        require(r["key"] == key and len(r["data"]) == len(SEEDS), "old run")
        require(value_digest(r["data"]) == r["check"], "run digest")
        return i, digest(target)
    size = {len(p["variables"]) for p in programs if p}
    require(len(size) <= 1, "variable count")
    data = []
    for seed in SEEDS:
        rng = np.random.default_rng([165, i, seed])
        order = rng.permutation(next(iter(size), 0)).tolist()
        choices = []
        dense = []
        signature = []
        for j, m in enumerate(programs):
            if not m:
                choices.extend([None] * (3 if j == 0 else 1))
                dense.append(None)
                signature.append(None)
                continue
            a = numerical(m, order, rng)
            ans, all_joined = kernel.solve(a, seed, j == 0)
            dense.append(all_joined)
            choices.extend(restore(m, a, order, ans))
            signature.append(value_digest(a))
        require(len(choices) == 4, "arms")
        data.append(
            dict(seed=seed, order=order, code=signature, dense=dense, choices=choices)
        )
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
            for i, h in pool.map(one, [(binding, i, p) for i, p in enumerate(bank)]):
                require(i == len(hashes), "slot")
                hashes.append(h)
                if len(hashes) % 24 == 0:
                    print("FROZEN", len(hashes), COUNT, flush=True)
        require(len(hashes) == COUNT, "panel")
        print("DONE", sealed(FROZEN, dict(plan=binding, hashes=hashes)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "status"))
    parser.add_argument("--workers", type=int, default=6)
    a = parser.parse_args()
    if a.action == "run":
        run(a.workers)
    else:
        print("CACHED", len(list(CACHE.glob("*.json"))), COUNT, FROZEN.exists())
