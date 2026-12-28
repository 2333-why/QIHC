"""Use no target data until all agreement-based decisions have been frozen."""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
import sys
from experiments.msrc_cover_v1.run import (
    cases,
    SEEDS,
    OUT as OLD,
    dest as previous,
    require,
    load,
    save,
    digest,
    value_digest,
    worker_lock,
    adjacency,
)
from .merge import policy

PIN = "5e7b6ad5631c8dcd6aff21a0433d962136226a91cc97a968e05c78b53ae44763"
OUT = OLD.parent / "E005-1.69_merge"


def version():
    p = Path(__file__)
    return value_digest([PIN, digest(p), digest(p.with_name("merge.py"))])


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def one(job):
    c, h, b = job
    require(digest(previous(c)) == h, "parent solution")
    p = dest(c)
    if p.exists():
        require(load(p)["code"] == b, "revision")
        return digest(p)
    a = adjacency(c)
    expected = load(previous(c))["out"]["gibbs"]
    out = defaultdict(list)
    lengths = []
    for s, x in zip(SEEDS, expected, strict=True):
        d, n = policy(a, c["id"], s, x)
        lengths.append(n)
        for k, y in d.items():
            out[k].append(y)
    save(p, dict(code=b, id=c["id"], lengths=lengths, out=out))
    return digest(p)


def replay():
    f = OLD / "frozen.json"
    require(digest(f) == PIN, "parent")
    b = version()
    args = [(c, h, b) for c, h in zip(cases(), load(f)["hashes"], strict=True)]
    hs = []
    with ProcessPoolExecutor(8) as pool:
        for i, h in enumerate(pool.map(one, args, chunksize=2), 1):
            hs.append(h)
            if i % 100 == 0:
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
        print(sum(dest(c).exists() for c in cases()), "of 563")
    else:
        with worker_lock(OUT / "run.lock"):
            if cmd == "replay":
                replay()
            elif cmd == "report":
                from .score import report

                report()
            else:
                raise ValueError(cmd)
