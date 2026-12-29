"""KPLIB, likr, CC BY 4.0. Source https://github.com/likr/kplib
Only the two small sizes at R01000. No upstream code is executed."""

import hashlib
import io
import math
import os
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments.blind_transfer_v1.common import (
    BASE,
    digest,
    load,
    save,
    worker_lock,
    require,
)
from experiments.blind_transfer_v1.replay import sealed


OUT = BASE / "results/E005-1.97-98_capacity"
ARCHIVE = BASE / "data/kplib-c5bea0df.git"
REV = "c5bea0df8169749caaba5ce7dfcf21437aa1ca5c"
URL = "https://github.com/likr/kplib.git"
CONTENT = "94262a7dc88b8cedba555753e438992797769b1c99cc4a44d146f57edfad30da"
CASES = OUT / "kplib/cases.json"
LOCK = OUT / "kplib/manifest.json"


def retrieve(repo=ARCHIVE):
    def git(*args, x=None):
        return subprocess.run(
            ["git", "-C", str(repo), *args],
            input=x,
            stdout=subprocess.PIPE,
            env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_NO_LAZY_FETCH="1"),
            timeout=180,
            check=True,
        ).stdout

    repo.mkdir(exist_ok=True, parents=True)
    if not (repo / "HEAD").exists():
        require(not list(repo.iterdir()), "dedicated source directory")
        git("init", "--bare", "-q")
    git("config", "remote.origin.url", URL)
    git("config", "remote.origin.promisor", "true")
    git(
        "fetch",
        "--quiet",
        "--no-tags",
        "--depth=1",
        "--filter=blob:limit=2100",
        "origin",
        REV,
    )
    rows = git("ls-tree", "-r", REV).decode("utf-8").splitlines()
    files = {
        v.split("\t")[1]: v.split()[2]
        for v in rows
        if "/n00050/R01000/" in v or "/n00100/R01000/" in v
    }
    require(len(files) == 2600, "KPLIB selection")
    raw = io.BytesIO(
        git("cat-file", "--batch", x="".join(h + "\n" for h in files.values()).encode())
    )
    h = hashlib.sha256()
    cases = []
    for name, key in files.items():
        a, t, length = raw.readline().strip().split()
        require(t == b"blob" and a.decode() == key, "object type")
        content = raw.read(int(length))
        require(raw.read(1) == b"\n", "batch stream")
        h.update(name.encode() + b"\0" + content)
        n, cap, *vals = map(int, content.split())
        series, size, ran, idx = name.split("/")
        require(
            size == f"n{n:05d}"
            and n in (50, 100)
            and ran == "R01000"
            and cap >= 0
            and len(vals) == 2 * n
            and min(vals) >= 0,
            "item data",
        )
        cid = f"k{series[:2]}_{n}_{idx[:-3]}"
        cases.append(
            dict(
                id=cid,
                series=series,
                source=name,
                hash=key,
                n=n,
                capacity=cap,
                profit=vals[0::2],
                weight=vals[1::2],
            )
        )
    require(
        h.hexdigest() == CONTENT and len({c["id"] for c in cases}) == 2600,
        "published content",
    )
    groups = Counter((c["series"], c["n"]) for c in cases)
    require(len(groups) == 26 and set(groups.values()) == {100}, "design")
    return cases


def as_model(c):
    # The public files contain capacities above the text parser's 10,000 limit.
    # Check the numeric data independently. No generated text is parsed here.
    require(
        len(c["profit"]) == len(c["weight"]) == c["n"] and 0 < c["n"] <= 100, "lengths"
    )
    require(
        all(
            type(v) is int and 0 <= v < 6000000
            for v in [*c["profit"], *c["weight"], c["capacity"]]
        ),
        "numeric ranges",
    )
    return dict(
        schema="bounded-integer-v2",
        variables=[dict(name=f"x{i}", lower=0, upper=1) for i in range(c["n"])],
        objective=dict(sense="max", linear=c["profit"], quadratic=[]),
        constraints=[dict(id="capacity", op="le", rhs=c["capacity"], a=c["weight"])],
        logic=[],
    )


def optimum(c):
    # Standard 0/1 DP. For nonzero weights a common divisor only rescales the capacity.
    g = math.gcd(*c["weight"]) or 1
    cap = c["capacity"] // g
    require(sum(c["profit"]) < 2**31 and cap < 6000000, "DP range")
    values = np.zeros(cap + 1, dtype=np.int32)
    for p, w in zip(c["profit"], c["weight"], strict=True):
        j = w // g
        if j <= cap:
            candidate = values[: cap + 1 - j] + p
            np.maximum(values[j:], candidate, out=values[j:])
    return int(values[cap])


def reference(c):
    from ortools.sat.python import cp_model

    f = OUT / "kplib/references" / (c["id"] + ".json")
    if f.exists():
        r = load(f)
        require(
            r["hash"] == c["hash"] and r["value"] == r["cpsat"] > 0, "saved reference"
        )
        return digest(f)
    expected = optimum(c)
    m = cp_model.CpModel()
    bits = [m.NewBoolVar("x" + str(i)) for i in range(c["n"])]
    m.Add(sum(w * x for w, x in zip(c["weight"], bits, strict=True)) <= c["capacity"])
    m.Maximize(sum(p * x for p, x in zip(c["profit"], bits, strict=True)))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 17
    solver.parameters.max_time_in_seconds = 30
    status = solver.Solve(m)
    require(status == cp_model.OPTIMAL, "no proof " + c["id"])
    z = [solver.Value(x) for x in bits]
    val = sum(a * b for a, b in zip(c["profit"], z, strict=True))
    require(
        sum(a * b for a, b in zip(c["weight"], z, strict=True)) <= c["capacity"]
        and val == expected
        and expected > 0,
        "reference mismatch",
    )
    save(f, dict(hash=c["hash"], value=expected, cpsat=val))
    return digest(f)


def prepare():
    with worker_lock(OUT / "kplib/prepare.lock"):
        if LOCK.exists():
            cases = external()
            print("READY", len(cases), digest(LOCK))
            return
        cases = retrieve()
        sealed(CASES, cases)
        print("CASES", len(cases), digest(CASES), flush=True)
        hashes = {}
        with ProcessPoolExecutor(4) as pool:
            for i, (c, h) in enumerate(
                zip(cases, pool.map(reference, cases, chunksize=2), strict=True), 1
            ):
                hashes[c["id"]] = h
                if i % 200 == 0:
                    print("REFERENCES", i, flush=True)
        print(
            "READY",
            sealed(
                LOCK,
                dict(revision=REV, content=CONTENT, cases=digest(CASES), hashes=hashes),
            ),
        )


def external():
    x = load(LOCK)
    require(
        x["revision"] == REV
        and x["content"] == CONTENT
        and x["cases"] == digest(CASES),
        "external source",
    )
    cs = load(CASES)
    require(len(cs) == len(x["hashes"]) == 2600, "complete")
    return cs


if __name__ == "__main__":
    prepare()
