"""Give conventional solvers the same exact conditional elimination, free of charge."""

import argparse
from importlib import metadata
from pathlib import Path
import random

import numpy as np

from experiments.chain_scale_v1 import report as prior
from experiments.chain_scale_v1 import study as timed
from experiments.scale_transfer_v1 import guard
from experiments.scale_matched_v1 import engines as specialized
from experiments.scale_cut_v1.engines import common, blob
from experiments.cut_profile_v1 import engine
from experiments.chain_scale_v1.study import (
    N,
    SEEDS,
    CAP,
    base,
    need,
    digest,
    load,
    value_digest,
    worker_lock,
    restore,
    objective,
)

ID = "E005-1.148"
ROOT = base.BASE / "results/E005-1.148_core"
PLAN = ROOT / "plan.json"
SEAL = ROOT / "frozen.json"
K = 4096
GENERAL = ("cp", "scip", "highs")
SPECIAL = ("sa", "tabu", "burer")
METHODS = GENERAL + SPECIAL
TESTS = ("general", "specialized", "portfolio")
CACHE = ROOT / "runs"


def backend():
    return dict(
        source=digest(Path(__file__)),
        guard=digest(Path(guard.__file__)),
        assembly=digest(Path(guard.__file__).with_name("timed.py")),
        highs=digest(Path(guard.__file__).with_name("highs.py")),
        matched=digest(Path(specialized.__file__)),
        matched_binary=digest(specialized.LIB),
        hp=metadata.version("highspy"),
    )


def settings():
    return dict(
        study=ID,
        backend=backend(),
        methods=list(METHODS),
        tests=list(TESTS),
        seed=148,
        repetitions=10000,
        k=K,
        deadline=CAP,
        seeds=list(SEEDS),
        upstream=prior.PIN,
        frozen=digest(timed.FROZEN),
    )


def setup(core, expected):
    check = timed.setup(core)
    specialized.compiled()
    need(
        set(check) == set(expected)
        and all(check[k] == expected[k] for k in expected if k != "head"),
        "environment",
    )


def prepare():
    with worker_lock(ROOT / "prepare.lock"):
        p, gs, h, hashes = prior.checked_plan()
        setup(p["cores"][0], p["environment"])
        need(len(gs) == N and len(hashes) == 20736 and h == prior.PIN, "prior")
        print("FROZEN PLAN", base.seal(PLAN, settings()))


def state():
    p, gs, key, hashes = prior.checked_plan()
    need(load(PLAN) == settings(), "settings")
    return p, gs, hashes, digest(PLAN)


def start(n, e, stream):
    greedy, _ = common(n, e, stream)
    expanded, keep, reduced, meta = engine.profile(n, e, 3, greedy)
    initial = greedy[keep]
    if len(keep) and initial[0]:
        initial = 1 - initial
    b = int(meta[2])
    unit = int(meta[3])
    need(len(keep) == meta[0] and unit in (1, 2) and len(reduced) == meta[1], "profile")
    need(objective(expanded, e) >= objective(greedy, e), "start")
    need(
        b + unit * objective(initial, reduced) == 2 * objective(expanded, e),
        "start score",
    )
    return keep, reduced, initial, b, unit, expanded, int(objective(greedy, e))


def restore_core(n, e, profile, bits):
    keep, edges, warm, b, unit, _, _ = profile
    full = np.zeros(n, dtype=np.uint8)
    full[keep] = bits
    decision, idx, h, meta = engine.profile(n, e, 3, full)
    need(
        np.array_equal(idx, keep)
        and np.array_equal(h, edges)
        and tuple(meta[2:4]) == (b, unit),
        "same eliminated graph",
    )
    need(
        2 * objective(decision, e) == b + unit * objective(bits, edges)
        and np.array_equal(decision[keep], bits),
        "extension",
    )
    return decision


def compare(n, e, profile, baseline):
    keep, reduced, initial, b, unit, decoded, value = profile
    for r in baseline.values():
        v = r["stats"]
        need(
            (len(keep), len(reduced), b, unit, value)
            == tuple(
                v[z] for z in ("core_vertices", "core_edges", "offset", "scale", "warm")
            ),
            "matched core",
        )
        need(
            v["ready_ms"] > CAP or objective(decoded, e) == v["decoded_warm"],
            "matched initialization",
        )


def execute(method, n, e, profile, stream):
    keep, reduced, initial, b, unit, decoded, greedy = profile
    need(method in METHODS, "method")
    if not len(keep):
        return dict(
            status="EMPTY",
            certified=True,
            elapsed=0.0,
            assembly=0.0,
            ms=0.0,
            core=0,
            mask=blob(decoded),
            cut=objective(decoded, e),
            active=0,
        )
    runner = guard.watched if method in GENERAL else specialized.run
    out = runner(method, reduced, initial, stream, (CAP,), 0.0)
    hit = out["search"][0]
    bits = restore(hit["x"], len(keep))
    expanded = restore_core(n, e, profile, bits)
    return dict(
        status=out["status"],
        certified=bool(out["certified"]),
        elapsed=float(out["solve_ms"]),
        assembly=float(out["prep_ms"]),
        ms=float(hit["ms"]),
        core=int(hit["v"]),
        mask=blob(expanded),
        cut=objective(expanded, e),
        active=len(keep),
    )


def check(r, n, e, profile, full=False):
    keep, edges, warm, b, unit, initial, greedy = profile
    x = restore(r["mask"], n)
    val = objective(x, e)
    core = objective(x[keep], edges)
    need(
        val == r["cut"] and core == r["core"] and 2 * val == b + unit * core, "real cut"
    )
    need(
        val >= objective(initial, e) >= greedy and r["active"] == len(keep), "incumbent"
    )
    need((r["status"] == "EMPTY") == (len(keep) == 0), "no residual work")
    need(
        0 <= r["ms"] <= CAP and (r["elapsed"] >= CAP or r["certified"]), "valid timing"
    )
    if not len(keep):
        need(r["certified"] and r["ms"] == 0 and np.array_equal(initial, x), "empty")
    if full:
        need(
            np.array_equal(x, restore_core(n, e, profile, x[keep])),
            "reconstructed bits",
        )
    return r


def order(name, seed):
    x = list(METHODS)
    random.Random(base.rng_seed(ID, "order", name, seed)).shuffle(x)
    return x


def file(name, seed, method):
    return CACHE / name / f"{seed}-{method}.json"


def inputs(p, hashes, name, g, seed, n, e):
    need(base.filekey(e) == p["hashes"][name][str(K)] and n == g["n"] * K, "input")
    stream = timed.seed_for(name, K, seed)
    profile = start(n, e, stream)
    benchmark = {
        m: prior.read(p, prior.PIN, hashes, name, K, n, e, seed, m)
        for m in ("heat3", "cyclic3")
    }
    compare(n, e, profile, benchmark)
    return stream, profile, benchmark


def run(j):
    with worker_lock(ROOT / f"worker-{j}.lock"):
        p, graphs, hashes, h = state()
        need(0 <= j < len(p["cores"]), "job")
        setup(p["cores"][j], p["environment"])
        ledger = {}
        jobs = [g for g, tag in p["dispatch"].items() if tag == j]
        random.Random(base.rng_seed(ID, "shard", j)).shuffle(jobs)
        for i, name in enumerate(jobs):
            g = graphs[name]
            n, e = timed.make(name, g, K)
            for seed in SEEDS:
                stream, profile, _ = inputs(p, hashes, name, g, seed, n, e)
                for method in order(name, seed):
                    f = file(name, seed, method)
                    spec = value_digest([h, j, name, seed, stream, method])
                    if f.is_file():
                        row = load(f)
                        need(
                            row["binding"] == spec
                            and row["hash"] == value_digest(row["result"]),
                            "resume",
                        )
                        check(row["result"], n, e, profile)
                    else:
                        r = check(execute(method, n, e, profile, stream), n, e, profile)
                        base.seal(f, dict(binding=spec, result=r, hash=value_digest(r)))
                    ledger[f.relative_to(CACHE).as_posix()] = digest(f)
                print(base.stamp(), j, i + 1, len(jobs), len(ledger), flush=True)
        print(
            "FINISHED",
            j,
            base.seal(ROOT / f"done-{j}.json", dict(plan=h, files=ledger)),
            flush=True,
        )


def seal():
    with worker_lock(ROOT / "seal.lock"):
        p, graphs, hashes, h = state()
        all_files = {}
        for j, _ in enumerate(p["cores"]):
            record = load(ROOT / f"done-{j}.json")
            need(record["plan"] == h, "archive identity")
            files = record["files"]
            expected = set()
            for name, job in p["dispatch"].items():
                if job != j:
                    continue
                for seed in SEEDS:
                    for m in METHODS:
                        f = file(name, seed, m)
                        key = f.relative_to(CACHE).as_posix()
                        need(digest(f) == files[key], "changed return")
                        expected.add(key)
            need(
                set(files) == expected and not set(files).intersection(all_files),
                "allocation",
            )
            all_files.update(files)
        need(len(all_files) == N * len(METHODS) * len(SEEDS), "incomplete")
        print("ARCHIVE", base.seal(SEAL, dict(plan=h, files=all_files)))


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=["prepare", "run", "seal", "status"])
    arg.add_argument("--shard", type=int)
    a = arg.parse_args()
    if a.action == "prepare":
        prepare()
    if a.action == "run":
        run(a.shard)
    if a.action == "seal":
        seal()
    if a.action == "status":
        print(
            "RECORDS",
            len(list(CACHE.glob("*/*.json"))),
            N * len(METHODS) * len(SEEDS),
            SEAL.exists(),
        )
