"""Frozen archive experiments on the exact same input programs as the matched ablations."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from experiments.full_policy_v1.run import (
    BASE,
    OUT as BEFORE,
    dest as previous,
    require,
    models,
    bindings,
    rows,
    digest,
    load,
    save,
    worker_lock,
    value_digest,
    SEEDS,
    factors,
)
from .readout import finish

PIN = "4a8f0e6108708e5c80db9c7c6262a8e4ab182a8f0145b04de06f49138501d612"
OUT = BASE / "results/E005-1.64_archive"


def version():
    p = Path(__file__)
    return value_digest([PIN, digest(p), digest(p.with_name("readout.py"))])


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def one(item):
    c, hashes, h, b = item
    p = dest(c)
    if p.exists():
        require(load(p)["version"] == b, "revision")
        return digest(p)
    require(digest(previous(c)) == h, "prior controls")
    old = load(previous(c))["out"]
    out = {k: v for k, v in old.items() if k.endswith("_local")}
    cached = {}
    items = models(c, hashes)
    for tag, m in [*items.items(), ("metropolis", items["fresh_post"])]:
        key = (value_digest(m), tag == "metropolis")
        if key not in cached:
            z = old[tag]
            if (
                m
                and len(m["variables"]) >= 8
                and not m["logic"]
                and all((v["lower"], v["upper"]) == (0, 1) for v in m["variables"])
            ):
                fac = factors(m)
                if not np.all(fac[1] | np.eye(len(m["variables"]), dtype=bool)):
                    z = [finish(m, fac, c["id"], s, key[1]) for s in SEEDS]
            cached[key] = z
        out[tag] = cached[key]
    out["sampled"] = old["fresh_post"]
    save(p, dict(version=b, out=out))
    return digest(p)


def replay():
    f = BEFORE / "frozen.json"
    require(digest(f) == PIN, "parent")
    b = version()
    args = [
        (c, z, h, b)
        for c, z, h in zip(rows(), bindings(), load(f)["hashes"], strict=True)
    ]
    result = []
    with ProcessPoolExecutor(8) as pool:
        for i, h in enumerate(pool.map(one, args, chunksize=2), 1):
            result.append(h)
            if i % 300 == 0:
                print("progress", i, flush=True)
    p = OUT / "frozen.json"
    v = dict(version=b, hashes=result)
    if p.exists():
        require(load(p) == v, "previous freeze")
    else:
        save(p, v)
    print("done", digest(p))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        print(sum(dest(c).exists() for c in rows()), "of 2299")
    else:
        with worker_lock(OUT / "run.lock"):
            if cmd == "replay":
                replay()
            elif cmd == "report":
                from .score import report

                report()
            else:
                raise ValueError(cmd)
