"""Fixed-cost replay with a choice of sampling law and a separate choice of reader."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys

import numpy as np

from experiments.paper_evidence_v1 import cut_replay as play
from qihc.experiment_runtime.storage import save
from . import design as d
from .design import (
    ROOT,
    SEEDS,
    TAGS,
    load,
    digest,
    value_digest,
    sealed,
    need,
    worker_lock,
)

FIELDS = ("raw0", "raw1", "early0", "early1", "sample0", "sample1", "late01", "late10")
REPLAY = ROOT / "returns"


def settings():
    return dict(
        panel=digest(d.LOCK),
        version=digest(Path(__file__)),
        engine=digest(Path(play.__file__)),
        fields=list(FIELDS),
        numpy=np.__version__,
        python=list(sys.version_info[:3]),
    )


def record(graph, seed, law, reader, cache):
    key = value_digest([law, reader])
    if key not in cache:
        r, _, stream, _ = play.trajectory(graph, seed, [law, reader])
        samples = np.concatenate(
            (stream[:16], stream[16:].reshape(37, 4, 16)[:, 3].reshape(-1))
        )
        x = ((samples[:, None] >> np.arange(len(law[0]))) & 1).astype(int)
        chosen = int(samples[play.costs(play.form(law), x).argmin()])
        trace = hashlib.sha256(samples.astype("<u4").tobytes()).hexdigest()
        cache[key] = (r["raw"], r["native"], chosen, trace)
    return cache[key]


def solve(graph, models):
    result = {}
    for seed in SEEDS:
        cache = {}
        for tag in TAGS:
            x = models[tag]
            if x is None:
                continue
            raw0, raw1, new0, new1 = x
            # Dispatch both possible values. An actual request selects one.
            a = record(graph, seed, raw0, raw0, cache)
            b = record(graph, seed, raw1, raw1, cache)
            y = record(graph, seed, new0, new1, cache)
            z = record(graph, seed, new1, new0, cache)
            need(a[0] == a[1] and b[0] == b[1], "identity")
            result.setdefault(tag, []).append(
                dict(
                    seed=seed,
                    raw0=a[0],
                    raw1=b[0],
                    early0=y[0],
                    early1=z[0],
                    sample0=y[2],
                    sample1=z[2],
                    late01=y[1],
                    late10=z[1],
                    streams=[v[3] for v in (a, b, y, z)],
                )
            )
    return result


def path(name):
    return REPLAY / (name + ".json")


def check(f, cfg, models):
    r = load(f)
    data = r["values"]
    need(
        r["settings"] == cfg
        and value_digest(data) == r["sha"]
        and set(data) == {t for t in TAGS if models[t] is not None},
        "run binding",
    )
    for tag, rows in data.items():
        need([v["seed"] for v in rows] == list(SEEDS), "seeds")
        n = len(models[tag][0][0])
        for v in rows:
            need(
                set(v) == set(FIELDS) | {"seed", "streams"}
                and all(type(v[k]) is int and 0 <= v[k] < (1 << n) for k in FIELDS)
                and len(v["streams"]) == 4
                and all(len(h) == 64 for h in v["streams"]),
                "answer",
            )
    return data


def one(job):
    name, models, cfg = job
    f = path(name)
    if not f.exists():
        values = solve(name, models)
        save(f, dict(settings=cfg, values=values, sha=value_digest(values)))
    check(f, cfg, models)
    return name, digest(f)


def jobs():
    gs, models = d.source()
    cfg = settings()
    return (
        gs,
        cfg,
        [
            (k, m, dict(cfg, name=k, programs=value_digest(m)))
            for k, m in sorted(models.items())
        ],
    )


def run(workers):
    need(1 <= workers <= 8, "process count")
    with worker_lock(ROOT / "run.lock"):
        gs, cfg, items = jobs()
        hashes = {}
        with ProcessPoolExecutor(workers) as pool:
            for name, h in pool.map(one, items):
                hashes[name] = h
                if not len(hashes) % 24:
                    print("REPLAY", len(hashes), flush=True)
        need(set(hashes) == set(gs), "coverage")
        print("FROZEN", sealed(d.FROZEN, dict(settings=cfg, files=hashes)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    run(p.parse_args().workers)
