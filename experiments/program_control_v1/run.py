"""Factorial replay with one generation per model and instance. No access to references."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from experiments.confirm_v1.common import SEEDS
from experiments.confirm_v1.assets import BASE
from experiments.contract_feedback_v1.archive import (
    require,
    load,
    save,
    digest,
    inputs,
    old,
    TARGET,
    BIND,
)
from experiments.contract_feedback_v1.run import fetch
from experiments.contract_feedback_v1.projection import project
from qihc.experiment_runtime.storage import value_digest, worker_lock
from .policy import run_policy

OUT = BASE / "results/E005-1.59_program"


def version():
    p = Path(__file__)
    return value_digest([BIND, digest(p), digest(p.with_name("policy.py"))])


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def factorial(cid, models):
    groups = {}
    for tag, (m, y) in models.items():
        groups[tag + "_raw"] = m
        groups[tag + "_post"] = y
    outcomes = defaultdict(list)
    for s in SEEDS:
        cache = {}
        for key in ["fresh_post"] + [t for t in groups if t != "fresh_post"]:
            m = groups[key]
            h = value_digest(m)
            if h not in cache:
                cache[h] = run_policy(m, cid, s, key == "fresh_post")
            for arm, x in cache[h].items():
                if arm in ("fixed", "program") or key == "fresh_post":
                    outcomes[key + "_" + arm].append(x)
    return outcomes


def worker(args):
    c, f, b = args
    p = dest(c)
    if p.exists():
        require(load(p)["version"] == b, "version")
        return digest(p)
    labels = (
        ("sft", "equal", "fresh", "base")
        if c["dataset"] == "confirm"
        else ("fresh", "base")
    )
    models = {}
    for tag in labels:
        m = fetch(tag, c, f[tag])["model"]
        y, _ = project(c["question"], m)
        models[tag] = (m, y)
    save(p, dict(version=b, out=factorial(c["id"], models)))
    return digest(p)


def replay():
    require(load(TARGET / "verified.json")["manifest"] == BIND, "audit required")
    files = []
    for i in (46, 49):
        folder = old(i)
        require(
            digest(folder / "frozen.json") == load(folder / "report.json")["files"],
            "frozen",
        )
        files += load(folder / "frozen.json")
    b = version()
    rows = [(c, f, b) for c, f in zip(inputs(), files, strict=True)]
    hs = []
    with ProcessPoolExecutor(8) as pool:
        for j, h in enumerate(pool.map(worker, rows, chunksize=2), 1):
            hs.append(h)
            if j % 150 == 0:
                print("progress", j, flush=True)
    f = OUT / "frozen.json"
    state = dict(version=b, hashes=hs)
    if f.exists():
        require(load(f) == state, "prior freeze")
    else:
        save(f, state)
    print("done", digest(f))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "status":
        print(sum(dest(c).exists() for c in inputs()), "of 1519")
    else:
        with worker_lock(OUT / "run.lock"):
            if mode == "replay":
                replay()
            elif mode == "report":
                from .score import report

                report()
            else:
                raise ValueError(mode)
