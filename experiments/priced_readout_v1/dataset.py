"""KPLIB by likr, CC BY 4.0. Reuse the pinned small-object fetch and reference DP.
Filter the second numerical range against the first before solving."""

import io
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
import subprocess
from experiments.capacity_readout_v1 import dataset as kp
from experiments.blind_transfer_v1.common import (
    BASE,
    digest,
    load,
    require,
    save,
    worker_lock,
)
from experiments.blind_transfer_v1.replay import sealed
from qihc.experiment_runtime.storage import value_digest

OUT = BASE / "results/E005-1.99-100_priced"
R = OUT / "reserved"
CASES = R / "cases.json"
LOCK = R / "manifest.json"
SOURCE = "67235df2725e3f6dcb2a1ccd1465ddfd39dc4318b164ea229148a8a63ba40ffe"


def normalized(c):
    w, p = c["weight"], c["profit"]
    u, v = math.gcd(*w) or 1, math.gcd(*p) or 1
    return c["capacity"] // u, tuple(
        sorted((a // u, b // v) for a, b in zip(w, p, strict=True))
    )


def records(existing, repo=kp.ARCHIVE):
    def git(*args, x=None):
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            input=x,
            stdout=subprocess.PIPE,
            env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_NO_LAZY_FETCH="1"),
            timeout=180,
            check=True,
        ).stdout

    rows = git("ls-tree", "-r", kp.REV).decode("utf-8").splitlines()
    files = {
        v.split("\t")[1]: v.split()[2]
        for v in rows
        if "/n00050/R10000/" in v or "/n00100/R10000/" in v
    }
    require(len(files) == 2600, "inventory")
    blobs = io.BytesIO(
        git("cat-file", "--batch", x="".join(h + "\n" for h in files.values()).encode())
    )
    h = hashlib.sha256()
    cases, dropped = [], []
    seen = {normalized(c): c["id"] for c in existing}
    require(len(seen) == 2600, "reference inventory")
    for path, key in files.items():
        name, kind, nbytes = blobs.readline().strip().split()
        require(name.decode() == key and kind == b"blob", "KPLIB object")
        data = blobs.read(int(nbytes))
        require(blobs.read(1) == b"\n", "batch framing")
        h.update(path.encode() + b"\0" + data)
        n, cap, *rest = map(int, data.split())
        series, size, ran, idx = path.split("/")
        require(
            n in (50, 100)
            and size == f"n{n:05d}"
            and len(rest) == 2 * n
            and ran == "R10000"
            and min(rest) >= 0,
            "file",
        )
        c = dict(
            id=f"r{series[:2]}_{n}_{idx[:-3]}",
            series=series,
            source=path,
            hash=key,
            n=n,
            capacity=cap,
            profit=rest[::2],
            weight=rest[1::2],
        )
        require(min(c["weight"]) > 0, "positive weights")
        z = normalized(c)
        if z in seen:
            dropped.append((c["id"], seen[z]))
        else:
            seen[z] = c["id"]
            cases.append(c)
    require(h.hexdigest() == SOURCE, "data SHA")
    require(
        Counter(c["n"] for c in cases) == {50: 1199, 100: 1199}
        and len({c["id"] for c in cases}) == 2398,
        "dedup",
    )
    require(Counter(t[0][:3] for t in dropped) == {"r06": 200, "r09": 2}, "exclusions")
    return cases, dropped


def one(c):
    from ortools.sat.python import cp_model

    p = R / "references" / (c["id"] + ".json")
    if p.is_file():
        x = load(p)
        require(x["hash"] == c["hash"] and x["optimum"] == x["cp"] > 0, "source")
        return digest(p)
    dp = kp.optimum(c)
    m = cp_model.CpModel()
    items = [m.NewBoolVar("x" + str(i)) for i in range(c["n"])]
    m.Add(sum(x * w for x, w in zip(items, c["weight"], strict=True)) <= c["capacity"])
    m.Maximize(sum(x * v for x, v in zip(items, c["profit"], strict=True)))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 60
    solver.parameters.random_seed = 17
    require(solver.Solve(m) == cp_model.OPTIMAL, "certificate " + c["id"])
    z = [solver.Value(x) for x in items]
    cost = sum(w * x for w, x in zip(c["weight"], z, strict=True))
    profit = sum(v * x for v, x in zip(c["profit"], z, strict=True))
    require(
        cost <= c["capacity"] and dp == profit and dp > 0, "independent verification"
    )
    save(p, dict(hash=c["hash"], optimum=dp, cp=profit))
    return digest(p)


def verify():
    x = load(LOCK)
    require(
        x["revision"] == kp.REV
        and x["source"] == SOURCE
        and x["cases"] == digest(CASES)
        and x["history"] == kp.CONTENT,
        "manifest",
    )
    cs = load(CASES)
    require(len(cs) == len(x["hashes"]) == 2398, "size")
    return cs


def prepare():
    with worker_lock(R / "prepare.lock"):
        if LOCK.exists():
            print("READY", len(verify()), digest(LOCK))
            return
        existing = (
            kp.external() if kp.LOCK.exists() and kp.ARCHIVE.is_dir() else kp.retrieve()
        )
        cs, drops = records(existing)
        sealed(CASES, cs)
        print("KEPT", len(cs), "DROP", len(drops), digest(CASES), flush=True)
        hashes = {}
        with ProcessPoolExecutor(4) as pool:
            for i, (c, v) in enumerate(
                zip(cs, pool.map(one, cs, chunksize=2), strict=True), 1
            ):
                hashes[c["id"]] = v
                if i % 200 == 0:
                    print("VERIFIED", i, flush=True)
        v = sealed(
            LOCK,
            dict(
                revision=kp.REV,
                history=kp.CONTENT,
                source=SOURCE,
                cases=digest(CASES),
                hashes=hashes,
                dropped=len(drops),
                drop_sha=value_digest(drops),
            ),
        )
        print("READY", len(cs), v)


if __name__ == "__main__":
    prepare()
