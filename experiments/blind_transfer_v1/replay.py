"""Sealed decision stage for E005-1.71--77. No reference file is read here."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
from experiments.full_policy_v1.run import policy, factors
from experiments.full_policy_v1.controls import highs
from experiments.conditional_archive_v1.readout import finish
from experiments.contract_feedback_v1.projection import project, displaced
from .common import (
    OUT,
    SEEDS,
    LANES,
    MAN,
    digest,
    load,
    save,
    code,
    worker_lock,
    inputs,
    output,
    pred,
    decision,
    require,
    value_digest,
)
from .preflight import lane_file


def sealed(path, value):
    if path.is_file():
        require(load(path) == value, "old snapshot differs: " + str(path))
    else:
        save(path, value)
    return digest(path)


def manifest(tag, cases):
    lane = next(j for j, vv in LANES.items() if tag in vv)
    f = output(tag) / "frozen.json"
    item = load(f)
    require(
        item["settings"]
        == dict(
            code=code(["infer.py"]),
            man=digest(MAN),
            lane=lane,
            config=digest(lane_file(lane)),
            tag=tag,
        ),
        "prediction settings",
    )
    require(set(item["hashes"]) == {c["id"] for c in cases}, "prediction ids")
    return item, digest(f)


def block(m):
    if (
        not m
        or len(m["variables"]) < 8
        or m["logic"]
        or any((v["lower"], v["upper"]) != (0, 1) for v in m["variables"])
    ):
        return None
    fac = factors(m)
    if bool(np.all(fac[1] | np.eye(len(m["variables"]), dtype=bool))):
        return None
    return fac


def choose(c, m):
    """Condition on the emitted program and problem statement only."""
    cid = c["id"]
    y, kind = project(c["question"], m)
    wrong = displaced(m, y, kind)
    cache = {}
    which = {}
    times = {}
    for k, a in (("post", y), ("raw", m), ("displaced", wrong)):
        h = value_digest(a)
        start = time.perf_counter()
        if h not in cache:
            fac = block(a)
            shared = [policy(a, cid, s, k == "post") for s in SEEDS]
            sampled, local, met = [[r[j] for r in shared] for j in range(3)]
            full = (
                sampled
                if fac is None
                else [finish(a, fac, cid, s, False) for s in SEEDS]
            )
            if k == "post" and fac is not None:
                met = [finish(a, fac, cid, s, True) for s in SEEDS]
            cache[h] = dict(
                full=full,
                local=local,
                sampled=sampled,
                metropolis=met,
                block=fac is not None,
            )
        times[k] = time.perf_counter() - start
        which[k] = cache[h]
    post = which["post"]
    raw = which["raw"]
    out = dict(
        full=post["full"],
        local=post["local"],
        sampled=post["sampled"],
        raw=raw["full"],
        raw_local=raw["local"],
        displaced=which["displaced"]["full"],
        metropolis=post["metropolis"],
    )
    exact, status, done = {}, {}, {}
    for tag, a in (("highs", y), ("highs_raw", m)):
        h = value_digest(a)
        start = time.perf_counter()
        if h not in done:
            done[h] = highs(a)
        exact[tag], status[tag] = done[h]
        times[tag] = time.perf_counter() - start
    return dict(
        kind=kind,
        model=value_digest(y),
        out=out,
        block=post["block"],
        raw_block=raw["block"],
        exact=exact,
        status=status,
        seconds=times,
    )


def one(item):
    tag, c, sha, settings, rev = item
    p = pred(tag, c)
    require(digest(p) == sha, "changed prediction")
    result = decision(tag, c)
    if result.exists():
        row = load(result)
        require(
            row["case"] == c["id"]
            and row["binding"] == rev
            and row["prediction"] == sha,
            "decision binding",
        )
    else:
        row = load(p)
        require(
            row["case_id"] == c["id"] and row["settings"] == settings, "prediction row"
        )
        data = choose(c, row["value"]["model"])
        save(result, dict(case=c["id"], prediction=sha, binding=rev, **data))
    return digest(result)


def version():
    repo = Path(__file__).resolve().parents[2]
    paths = [
        "experiments/" + f
        for f in (
            "conditional_archive_v1/readout.py",
            "conditional_search_v1/block.py",
            "full_policy_v1/run.py",
            "full_policy_v1/controls.py",
            "feedback_blocks_v1/kernel.py",
            "contract_feedback_v1/projection.py",
            "sampler_transfer_v1/search.py",
            "program_control_v1/policy.py",
            "contract_feedback_v1/moves.py",
        )
    ]
    paths += [
        "qihc/" + f
        for f in (
            "generic/bounded.py",
            "generic/factor_search.py",
            "experiment_runtime/pbit_control.py",
        )
    ]
    return value_digest(
        [
            code(["replay.py", "common.py", "preflight.py"]),
            {f: digest(repo / f) for f in paths},
        ]
    )


def archive(tag):
    return OUT / "decisions" / tag / "frozen.json"


def replay(tag):
    with worker_lock(archive(tag).with_name("replay.lock")):
        _, cs = inputs()
        old, h = manifest(tag, cs)
        rev = dict(tables=h, solver=version(), seeds=list(SEEDS))
        tasks = [(tag, c, old["hashes"][c["id"]], old["settings"], rev) for c in cs]
        result = {}
        with ProcessPoolExecutor(6) as pool:
            for i, (c, sha) in enumerate(
                zip(cs, pool.map(one, tasks, chunksize=2), strict=True), 1
            ):
                result[c["id"]] = sha
                if i % 100 == 0:
                    print(tag, "decisions", i, flush=True)
        require(digest(output(tag) / "frozen.json") == h, "changed manifest")
        sha = sealed(archive(tag), dict(hashes=result, binding=rev))
        print(tag, "locked", len(cs), sha, flush=True)
