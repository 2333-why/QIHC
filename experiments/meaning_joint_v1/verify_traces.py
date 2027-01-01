"""Reproduce the eight decision masks from the public program and the mixed-link list.

This checker never imports the transition or feedback routines. It can run
against the numeric table before language scoring, or the final public archive.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from experiments.chain_test_v1.audit import read, confirm, check, TAGS

SEEDS = range(240301, 240317)
FIELDS = ("raw0", "raw1", "early0", "early1", "sample0", "sample1", "late01", "late10")


def models(program, negative, n):
    if program["usable"] == "0":
        return None
    p = json.loads(program["program"])
    o = p["objective"]
    sign = -1 if o["sense"] == "max" else 1
    b = np.array(o["linear"], dtype=np.int64) * sign
    q = np.zeros((n, n), np.int64)
    for i, j, w in o["quadratic"]:
        check(0 <= i < j < n and not q[i, j], "interaction")
        q[i, j] = q[j, i] = sign * w
    q1 = q.copy()
    for u, v in negative:
        q1[u, v] *= -1
        q1[v, u] *= -1
    residue = 2 * b + q.sum(1)

    def build(s, feedback):
        # If there are no edges the original contract leaves the writer alone.
        r = np.zeros_like(residue) if feedback and q.any() else residue
        b2 = r - s.sum(1)
        scale = 1 if (b2 % 2 == 0).all() else 2
        return (scale * b2 // 2, s * scale)

    return tuple(build(s, f) for f in (False, True) for s in (q, q1))


def rng(name, seed, role):
    key = json.dumps([name, seed, role]).encode()
    return np.random.default_rng(
        int.from_bytes(hashlib.sha256(key).digest()[:4], "big")
    )


def minimum(stacks, cost):
    a = np.concatenate(stacks, axis=0)
    linear, trans = cost
    ranking = (a * linear).sum(1) * 2 + ((a @ trans) * a).sum(1)
    x = a[np.argmin(ranking)]
    return sum(int(y) << j for j, y in enumerate(x))


def simulate(name, seed, model, reader):
    b, q = model
    norm = max(1, int(np.abs(b).sum() + np.abs(q).sum() // 2))
    n = len(b)
    order = rng(name, seed, "free162")
    draw = rng(name, seed, "search")
    x = draw.integers(2, size=(16, n))
    saved = [x]
    cross = [x]
    samples = [x]
    links = q != 0
    neighbors = [sum(1 << int(v) for v in np.flatnonzero(row)) for row in links]
    check(np.array_equal(links, reader[1] != 0), "fixed support")
    for paid in range(16, 1792, 48):
        unavailable = 0
        free = []
        for j in order.permutation(n).tolist():
            if not (unavailable >> j) & 1:
                free.append(j)
                unavailable |= neighbors[j]
        check(not q[np.ix_(free, free)].any(), "free variables")
        # Use the old state directly. Free sites have no interaction with each other.
        fields = b[free] + x @ q[:, free]
        cold = min(0.02, 0.25 / norm) ** (paid / 2048)
        p = 1 / (1 + np.exp(np.clip(fields / norm / cold, -700, 700)))
        y = x.copy()
        y[:, free] = draw.random(p.shape) < p
        samples.append(y)
        for dst, c in ((saved, model), (cross, reader)):
            mat = c[0][free] + x @ c[1][:, free]
            r = y.copy()
            r[:, free] = np.where(mat == 0, y[:, free], mat < 0)
            dst.append(r)
        x = y
    check(len(samples) == 38, "cost")
    states = np.vstack(samples)
    codes = np.sum(states << np.arange(n), axis=1, dtype=np.int64).astype("<u4")
    sha = hashlib.sha256(codes.tobytes()).hexdigest()
    return minimum(saved, model), minimum(cross, reader), minimum(samples, model), sha


def check_graph(job):
    name, n, neg, source, rows = job
    available = {t: models(source[t], neg, n) for t in TAGS}
    cache = {}

    def get(s, a, b):
        key = (s, *(k.tobytes() for p in (a, b) for k in p))
        if key not in cache:
            cache[key] = simulate(name, s, a, b)
        return cache[key]

    count = 0
    for tag in TAGS:
        m = available[tag]
        for seed in SEEDS:
            row = rows[tag, seed]
            if m is None:
                check(
                    not any(row[k] for k in FIELDS)
                    and not any(row["draws" + str(i)] for i in range(4)),
                    "invalid draft",
                )
                continue
            a, b, c, d = m
            i = get(seed, a, a)
            j = get(seed, b, b)
            k = get(seed, c, d)
            l = get(seed, d, c)
            observed = tuple(int(row[z]) for z in FIELDS)
            expected = (i[0], j[0], k[0], l[0], k[2], l[2], k[1], l[1])
            check(observed == expected, ("choice", name, seed, tag, observed, expected))
            check(
                [v[3] for v in (i, j, k, l)]
                == [row["draws" + str(p)] for p in range(4)],
                ("draws", name, seed, tag),
            )
            count += 1
    return name, count, len(cache)


def inputs(base, panels, answers):
    source = {k: {} for k in panels}
    data = {k: {} for k in panels}
    with ZipFile(base) as z:
        confirm(z)
        for p in read(z, "programs"):
            source[p["graph"]][p["writer"]] = p
    for r in answers:
        v = data[r["graph"]]
        k = (r["writer"], int(r["seed"]))
        check(k not in v, "duplicate")
        v[k] = r
    for name, g in sorted(panels.items()):
        check(len(data[name]) == 80 and len(source[name]) == 5, "coverage")
        neg = [g["edges"][i] for i in g["mixed"]]
        yield name, g["n"], neg, source[name], data[name]


def validate(base, src, workers):
    if src.is_dir():
        panel = json.loads((src / "settings.json").read_text(encoding="utf8"))
        with (src / "answers.csv").open(encoding="utf8", newline="") as f:
            jobs = list(inputs(base, panel, csv.DictReader(f)))
    else:
        with ZipFile(src) as z:
            panel = json.loads(z.read("settings.json"))
            jobs = list(inputs(base, panel, read(z, "answers")))
    check(len(jobs) == 576 and 0 < workers <= 8, "graphs")
    total = unique = 0
    with ProcessPoolExecutor(workers) as pool:
        for i, (_, n, runs) in enumerate(pool.map(check_graph, jobs), 1):
            total += n
            unique += runs
            if i % 24 == 0:
                print("RECONSTRUCTED", i, flush=True)
    print("VERIFIED", len(jobs), total, 8 * total, unique, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("joint", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    validate(args.base, args.joint, args.workers)
