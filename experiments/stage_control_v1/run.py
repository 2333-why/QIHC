"""Freeze decisions before opening the references."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import sys
from experiments.matched_blocks_v1.run import (
    BASE,
    OUT as PREV,
    dest as previous,
    require,
    load,
    save,
    worker_lock,
    digest,
    value_digest,
    models,
    bindings,
    rows,
    SEEDS,
)
from .policy import decide

PIN = "2d07552f21137466f78dfba4370e96a505a473f681fb2504985da8131b4d1b3a"
OUT = BASE / "results/E005-1.67_stages"


def version():
    p = Path(__file__)
    return value_digest([PIN, digest(p), digest(p.with_name("policy.py")), list(SEEDS)])


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def one(job):
    c, hashes, h, b = job
    require(digest(previous(c)) == h, "parent")
    p = dest(c)
    if p.exists():
        require(load(p)["code"] == b, "stale version")
        return digest(p)
    m = models(c, hashes)["fresh_post"]
    r = load(previous(c))
    out = defaultdict(list)
    for i, s in enumerate(SEEDS):
        vals, active = decide(
            m, c["id"], s, r["out"]["aligned"][i], r["out"]["by_degree"][i]
        )
        require(active == r["block"], "activation mismatch")
        for k, v in vals.items():
            out[k].append(v)
    save(p, dict(code=b, block=r["block"], out=out))
    return digest(p)


def replay():
    f = PREV / "frozen.json"
    require(digest(f) == PIN, "parent")
    b = version()
    args = [
        (c, z, h, b)
        for c, z, h in zip(rows(), bindings(), load(f)["hashes"], strict=True)
    ]
    hs = []
    with ProcessPoolExecutor(8) as pool:
        for i, h in enumerate(pool.map(one, args, chunksize=3), 1):
            hs.append(h)
            if i % 200 == 0:
                print("progress", i, flush=True)
    p = OUT / "frozen.json"
    v = dict(code=b, hashes=hs)
    if p.exists():
        require(load(p) == v, "old freeze")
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
