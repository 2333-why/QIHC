"""Independent counts of optimal decisions, also checking the exact certificates."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from experiments.optimal_face_v1 import study as proofs
from experiments.blind_transfer_v1.common import (
    BASE,
    digest,
    load,
    require,
    value_digest,
    worker_lock,
)
from experiments.blind_transfer_v1.replay import sealed
from experiments.contract_feedback_v1.projection import project
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from qihc.generic.bounded import validate

ROOT = BASE / "results/E005-1.113-114_counts"
CPP = Path(__file__).with_name("count.cpp")
SOURCE = proofs.paired_run
ARMS = ("before", "after")
METRICS = ("same", "uniform")


def build(folder):
    path = Path(folder) / "count"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(CPP),
            "-o",
            str(path),
        ],
        check=True,
    )
    return path


def pack(model, n):
    validate(model)
    require(len(model["variables"]) == n and not model["logic"], "size or logic")
    require(
        all((v["lower"], v["upper"]) == (0, 1) for v in model["variables"]), "binary"
    )
    o = model["objective"]
    sign = 1 if o["sense"] == "min" else -1
    data = [sign * int(v) for v in o["linear"]]
    data.append(len(o["quadratic"]))
    for i, j, w in o["quadratic"]:
        data.extend((int(i), int(j), sign * int(w)))
    data.append(len(model["constraints"]))
    for row in model["constraints"]:
        data.extend([{"eq": 0, "ge": 1, "le": -1}[row["op"]], int(row["rhs"])])
        data.extend(int(w) for w in row["a"])
    require(sum(abs(v) for v in data) < 2**60, "integer range")
    return tuple(data), sign


def enumerate_cube(executable, ref, raw, fixed):
    n = len(ref["variables"])
    require(1 <= n <= 28, "audit scope")
    codes, index = [], []
    for m in (ref, raw, fixed):
        if m is None:
            index.append(None)
            continue
        payload, sign = pack(m, n)
        if payload not in codes:
            codes.append(payload)
        index.append((codes.index(payload), sign))
    cmd = [n, len(codes)]
    for content in codes:
        cmd.extend(content)
    out = subprocess.run(
        [str(executable)],
        input=" ".join(map(str, cmd)) + "\n",
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=1800,
    )
    ans = [tuple(map(int, l.split())) for l in out.stdout.splitlines()]
    require(len(ans) == len(codes) and ans[0][1] == ans[0][2] > 0, "reference counts")
    result = []
    for pair in index:
        if pair is None:
            result.append((None, 0, 0, "invalid"))
            continue
        j, sign = pair
        objective, size, both = ans[j]
        require(0 <= both <= min(size, ans[0][1]) and size <= 2**n, "intersection")
        state = (
            "infeasible"
            if not size
            else "none" if not both else "all" if size == both else "mixed"
        )
        result.append((objective * sign if size else None, size, both, state))
    return result


def compute(task):
    exe, tag, case, ref, hashes, lock = task
    i = case["id"]
    file = ROOT / tag / "cases" / (i + ".json")
    if file.exists():
        prev = load(file)
        require(prev["id"] == i and prev["lock"] == lock, "previous result")
        return prev
    src = SOURCE.prior.folder(tag)[0] / (i + ".json")
    cert = proofs.locate(tag, i)
    require([digest(src), digest(cert)] == list(hashes), "input files")
    raw = load(src)["value"]["model"]
    fixed, _ = project(case["question"], raw)
    g, before, after = enumerate_cube(exe, ref["gold"], raw, fixed)
    require(g[0] == ref["optimum"], "original optimum " + i)
    q = load(cert)["proofs"]
    item = dict(
        id=i,
        lock=lock,
        family=case["family"],
        n=len(ref["gold"]["variables"]),
        gold=g[1],
    )
    for arm, (v, count, both, status) in zip(ARMS, (before, after), strict=True):
        require(
            status == q[arm]["state"] and v == q[arm].get("value"), "certificate " + i
        )
        item[arm] = dict(count=count, both=both)
    sealed(file, item)
    return item


def score(c, arm):
    n = c[arm]["count"]
    k = c[arm]["both"]
    return dict(
        same=int(n == k == c["gold"]),
        uniform=k / n if n else 0.0,
        coverage=k / c["gold"],
        subset=int(k == n and n > 0),
        some=int(k > 0),
        missing=int(n == 0),
    )


def overview(rows, tests):
    v = {"n": len(rows), "assignments": sum(2 ** c["n"] for c in rows)}
    panels = {a: [score(c, a) for c in rows] for a in ARMS}
    for a, x in panels.items():
        v[a] = {k: sum(r[k] for r in x) for k in x[0]}
    if tests:
        results = {}
        for k in METRICS:
            d = np.array([b[k] - a[k] for a, b in zip(*panels.values(), strict=True)])
            results[k] = paired(rows, d)
        holm(list(results.values()))
        v["tests"] = results
    return v


def run(exe, tag):
    cs, _, _, ps, _ = SOURCE.source(tag)
    refroot = SOURCE.first.OUT if tag == "fresh" else SOURCE.second.DATA
    refs = refroot / "references.json"
    require(digest(refs) == load(refroot / "manifest.json")["references"], "references")
    gold = load(refs)
    fd = proofs.ROOT / tag
    require(
        load(fd / "report.json")["source"] == digest(fd / "frozen.json"), "proof report"
    )
    hashes = load(fd / "frozen.json")["files"]
    cs = [c for c in cs if c["dataset"] == "novel"]
    require(
        set(hashes) == {c["id"] for c in cs}
        and len(cs) == len(hashes) == (432 if tag == "fresh" else 288),
        "scope",
    )
    config = dict(
        tag=tag,
        answer=value_digest(ps),
        sealed_proofs=digest(fd / "report.json"),
        references=digest(refs),
        python=digest(Path(__file__)),
        cpp=digest(CPP),
    )
    lock = value_digest(config)
    tasks = [
        (exe, tag, c, gold[c["id"]], (ps[c["id"]], hashes[c["id"]]), lock) for c in cs
    ]
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for r in pool.map(compute, tasks):
            rows.append(r)
            if len(rows) % 24 == 0:
                print("CHECKED", tag, len(rows), flush=True)
    dest = ROOT / tag
    data = sealed(dest / "rows.json", rows)
    groups = {"novel": overview(rows, True)}
    for f in sorted({r["family"] for r in rows}):
        groups[f] = overview([r for r in rows if r["family"] == f], False)
    archived = load(fd / "report.json")["groups"]["novel"]["groups"]
    for arm in ARMS:
        m = groups["novel"][arm]
        old = archived[arm]
        require(
            m["subset"] == old["all"] and m["some"] == old["all"] + old["mixed"],
            "proof totals",
        )
    h = sealed(dest / "report.json", dict(config=config, rows=data, groups=groups))
    print("COMPLETE", tag, h, groups["novel"])


if __name__ == "__main__":
    (tag,) = sys.argv[1:]
    require(tag in SOURCE.LABELS, "panel")
    with worker_lock(ROOT / tag / "count.lock"), tempfile.TemporaryDirectory() as temp:
        run(build(temp), tag)
