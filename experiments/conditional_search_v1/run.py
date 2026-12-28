"""Model-by-feedback analysis; rank-preserving replay of conditional p-bit readout."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from qihc.experiment_runtime.storage import value_digest, worker_lock
from experiments.confirm_v1.common import SEEDS
from experiments.confirm_v1.assets import BASE
from experiments.contract_feedback_v1.run import fetch, endpoints, location, POLICIES
from experiments.contract_feedback_v1.archive import (
    require,
    split,
    load,
    save,
    digest,
    inputs,
    old,
    TARGET,
    BIND,
)
from experiments.contract_feedback_v1.projection import project
from .block import conditional, factors

OUT = BASE / "results/E005-1.57-58_conditional"
FIRST = "7901831c135cbccfda8419917e94dc2af22233a4191ce2048eb618f370de32ea"
MODELS = ("base", "sft", "equal", "fresh")


def code():
    p = Path(__file__)
    return value_digest([BIND, FIRST, digest(p), digest(p.with_name("block.py"))])


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def decide(args):
    c, files, h, b = args
    p = dest(c)
    if p.exists():
        require(load(p)["version"] == b, "old cache")
        return digest(p)
    require(digest(location(c)) == h, "parent")
    data = load(location(c))
    mm = fetch("compile", c, data["source"]["compile"])["model"]
    routes = fetch("route", c, data["source"]["route"])["out"]
    y, kind = project(c["question"], mm)
    require(kind == data["kind"], "projection")
    cid = c["id"]
    alternatives = {}
    if files:
        for a in MODELS:
            m = fetch(a, c, files[a])["model"]
            v, k = project(c["question"], m)
            if k == "none":
                rec = None  # copy identical baseline scores after freezing
            elif v == y:
                rec = data["outputs"]["project"]
            else:
                rec = [endpoints(v, "pt", cid, s)["repaired"] for s in SEEDS]
            alternatives[a] = dict(edit=k, out=rec)
    results = []
    fac = factors(y) if y else None
    for s, r in zip(SEEDS, routes, strict=True):
        if r is None:
            results.append(None)
            continue
        actions = dict(r["decision"]["actions"], local=0)
        x = r["pilot"]["start"]
        cache = {j: conditional(y, fac, x, cid, s, j) for j in set(actions.values())}
        j = actions["real"]
        w = cache[j][1]
        record = {k: cache[actions[k]][0] for k in POLICIES}
        record["single"] = (
            conditional(y, fac, x, cid, s, j, True)[0] if max(w) > 1 else record["real"]
        )
        results.append(dict(width=w, out=record))
    save(p, dict(version=b, choices=results, alternatives=alternatives))
    return digest(p)


def replay():
    cases = inputs()
    f = TARGET / "frozen.json"
    require(digest(f) == FIRST, "previous replay")
    baseline = old(46) / "frozen.json"
    require(digest(baseline) == load(old(46) / "report.json")["files"], "base")
    locked = load(baseline) + [None] * 319
    b = code()
    args = [
        (c, l, h, b) for c, l, h in zip(cases, locked, load(f)["hashes"], strict=True)
    ]
    hashes = []
    with ProcessPoolExecutor(8) as pool:
        for i, v in enumerate(pool.map(decide, args, chunksize=3), 1):
            hashes.append(v)
            if i % 200 == 0:
                print("cases", i, flush=True)
    p = OUT / "frozen.json"
    value = dict(version=b, hashes=hashes)
    if p.exists():
        require(load(p) == value, "prior freeze")
    else:
        save(p, value)
    print("done", digest(p))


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
