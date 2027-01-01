"""Reconstruct both signs without knowing the correct rule or optimum."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from qihc.experiment_runtime.storage import save
from experiments.meaning_joint_v1 import design as joint
from experiments.meaning_joint_v1.study import FIELDS as COMMON
from experiments.chain_test_v1 import study as chain
from experiments.paper_evidence_v1 import cut_replay as play
from . import design as d, decode
from .design import require, digest, value_digest, load, SEEDS

TAGS = (*d.W, "compiler")
SPLIT = tuple("split%d%d" % (i, j) for i in range(2) for j in range(2))
FIELDS = (*COMMON, *SPLIT)
FOLDER = d.ROOT / "trajectories"
FREEZE = d.ROOT / "frozen.json"


def setting():
    return dict(
        design=digest(d.LOCK),
        source=digest(decode.manifest),
        code=[
            digest(Path(m.__file__))
            for m in (chain, joint, play, chain.study, chain.prev.infer)
        ],
        solver=digest(Path(__file__)),
        python=list(sys.version_info[:3]),
        numpy=np.__version__,
        fields=list(FIELDS),
        tags=list(TAGS),
    )


def formulation(tag, c, graph, prediction):
    if tag == "compiler":
        raw = ""
        m, cost = chain.compiler(c), [0, 0]
    else:
        v = prediction["value"]
        raw = v["raw"]
        m = chain.prev.infer.parse(c, raw)["model"]
        require(m == v["model"], "reparse")
        cost = [prediction["prompt_tokens"], prediction["completion_tokens"]]
    x, corrected, kind = chain.study.contract(c, m)
    item = dict(
        writer=tag,
        graph=c["graph"],
        kind=kind,
        raw=raw,
        program=json.dumps(m, ensure_ascii=False, separators=(",", ":")),
        parsed=int(m is not None),
        usable=int(x is not None),
        prompt=cost[0],
        completion=cost[1],
    )
    compiled = joint.programs(dict(graph, question=c["question"]), item)
    if compiled is not None:
        require(compiled[2] == chain.canonical(corrected), "feedback")
    return item, compiled


def source():
    graphs, cases, predictions = decode.local()
    all_rows = {}
    grouped = {}
    for c in cases:
        k = c["graph"]
        g = graphs[k]
        models = grouped[k] = {}
        for t in TAGS:
            pred = None if t == "compiler" else predictions[t][c["id"]]
            all_rows[k, t], models[t] = formulation(t, c, g, pred)
        require(models["compiler"] is not None, "known task")
    return graphs, cases, all_rows, grouped


def winners(codes, model):
    # The two halves are the first and last eight columns at every step.
    codes = np.asarray(codes, np.int64).reshape(38, 16)
    x = (codes.reshape(-1, 1) >> np.arange(len(model[0]))) & 1
    costs = play.costs(play.form(model), x).reshape(codes.shape)
    answer = []
    for cols in (slice(None), slice(0, 8), slice(8, 16)):
        q = costs[:, cols].ravel()
        j = int(q.argmin())
        answer.append((int(q[j]), int(codes[:, cols].ravel()[j])))
    return answer


def trajectory(name, seed, law, other):
    record, _, vector, alt = play.trajectory(name, seed, [law, other])
    blocks = vector[16:].reshape(37, 4, 16)
    samples = np.concatenate((vector[:16], blocks[:, 3].reshape(-1)))
    own = winners(np.concatenate((vector[:16], blocks[:, 2].reshape(-1))), law)
    cross = winners(np.concatenate((vector[:16], alt)), other)
    require(own[0][1] == record["raw"] and cross[0][1] == record["native"], "readout")
    return (
        own,
        cross,
        winners(samples, law)[0][1],
        hashlib.sha256(samples.astype("<u4").tobytes()).hexdigest(),
    )


def split(trajectories, first, reader):
    # On ties prefer the first half, independently of the assumed sign.
    left = trajectories[first][int(reader != first)][1]
    right = trajectories[1 - first][int(reader == first)][2]
    return min((left, right), key=lambda u: u[0])[1]


def simulate(name, seed, programs):
    memo = {}

    def once(a, b):
        key = value_digest([a, b])
        if key not in memo:
            memo[key] = trajectory(name, seed, a, b)
        return memo[key]

    result = {}
    for t, m in programs.items():
        if m is None:
            continue
        a, b, c, e = m
        u, v, y, z = once(a, a), once(b, b), once(c, e), once(e, c)
        masks = (
            u[0][0][1],
            v[0][0][1],
            y[0][0][1],
            z[0][0][1],
            y[2],
            z[2],
            y[1][0][1],
            z[1][0][1],
            *(split((y, z), i, j) for i in range(2) for j in range(2)),
        )
        result[t] = dict(
            zip(FIELDS, masks, strict=True),
            seed=seed,
            streams=[r[3] for r in (u, v, y, z)],
        )
    return result


def inspect(path, binding, models):
    x = load(path)
    require(
        x["binding"] == binding and value_digest(x["values"]) == x["check"],
        "batch integrity",
    )
    require(len(x["values"]) == len(SEEDS), "seed count")
    for seed, unit in zip(SEEDS, x["values"], strict=True):
        require(
            set(unit) == {k for k, v in models.items() if v is not None}, "eligible"
        )
        for tag, row in unit.items():
            require(
                set(row) == set(FIELDS) | {"seed", "streams"}
                and row["seed"] == seed
                and len(row["streams"]) == 4
                and all(len(s) == 64 for s in row["streams"])
                and all(
                    type(row[f]) is int and 0 <= row[f] < 2 ** len(models[tag][0][0])
                    for f in FIELDS
                ),
                "complete decisions",
            )
    return x["values"]


def path(name):
    return FOLDER / (name + ".json")


def job(key, model, settings):
    return (
        key,
        model,
        dict(run=value_digest(settings), graph=key, programs=value_digest(model)),
    )


def one(item):
    key, models, binding = item
    p = path(key)
    if not p.exists():
        values = [simulate(key, seed, models) for seed in SEEDS]
        save(p, dict(binding=binding, values=values, check=value_digest(values)))
    inspect(p, binding, models)
    return key, digest(p)


def run(workers):
    require(1 <= workers <= 8, "worker limit")
    with d.worker_lock(d.ROOT / "run.lock"):
        _, _, _, models = source()
        cfg = setting()
        todo = [job(k, v, cfg) for k, v in sorted(models.items())]
        results = {}
        with ProcessPoolExecutor(workers) as pool:
            for k, h in pool.map(one, todo):
                results[k] = h
                if not len(results) % 48:
                    print("REPLAY", len(results), flush=True)
        require(len(results) == d.N, "all graphs")
        print("FROZEN", d.sealed(FREEZE, dict(settings=cfg, files=results)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    run(p.parse_args().workers)
