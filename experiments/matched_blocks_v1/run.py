"""Fixed solver, fixed block widths, fixed time overlap. Only the masks are relabeled."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from experiments.conditional_archive_v1.run import (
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
    factors,
    rows,
    SEEDS,
)
from .masks import linear, bijections, calc

PIN = "e29c4ad01e8e3b2ca0c32eaf8be3da455d3d33185520b3b292ed386b30ba1ac6"
OUT = BASE / "results/E005-1.66_masks"
ARMS = ["aligned", "shuffled", "by_degree"]


def version():
    p = Path(__file__)
    return value_digest([PIN, digest(p), digest(p.with_name("masks.py")), list(SEEDS)])


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def one(job):
    c, hashes, parent_hash, code = job
    p = dest(c)
    require(digest(previous(c)) == parent_hash, "parent case")
    if p.exists():
        require(load(p)["code"] == code, "version")
        return digest(p)
    m = models(c, hashes)["fresh_post"]
    cid = c["id"]
    base = load(previous(c))["out"]["fresh_post"]
    fac = None
    if (
        m
        and len(m["variables"]) >= 8
        and not m["logic"]
        and all((v["lower"], v["upper"]) == (0, 1) for v in m["variables"])
    ):
        f = factors(m)
        if not np.all(f[1] | np.eye(len(m["variables"]), dtype=bool)):
            fac = f
    if fac is None:
        save(
            p,
            dict(
                code=code,
                block=False,
                out={k: base for k in ARMS},
                slots=0,
                conflicts={k: 0 for k in ARMS},
            ),
        )
        return digest(p)
    params = linear(m)
    out = {k: [] for k in ARMS}
    conflicts = {k: 0 for k in ARMS}
    slots = 0
    for i, s in enumerate(SEEDS):
        count = set()
        for key, perm in bijections(fac[1], cid, s).items():
            x, w, e = calc(m, fac, params, cid, s, perm)
            count.add(w)
            out[key].append(x)
            conflicts[key] += e
            if key == "aligned":
                require(x == base[i] and e == 0, "mismatched replay: " + cid)
                slots += w
        require(len(count) == 1, "width mismatch")
    save(p, dict(code=code, block=True, out=out, slots=slots, conflicts=conflicts))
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
