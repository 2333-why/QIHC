"""Replay the anonymous programs with integer fields and chronological tie handling."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.meaning_joint_v1.verify_traces import rng, models
from .audit import read, need, integrity, NUM, TAGS, KEYS, SEEDS


def best_of(states, cost):
    a = np.stack(states)
    n = a.shape[-1]
    flat = a.reshape(-1, n)
    b, q = cost
    v = (2 * flat * b + flat * (flat @ q)).sum(1).reshape(-1, 16)

    def choose(half):
        scores = v[:, half : half + 8]
        i, j = np.unravel_index(scores.argmin(), scores.shape)
        x = a[i, j + half]
        return int(scores[i, j]), int(sum(int(k) << p for p, k in enumerate(x)))

    left, right = choose(0), choose(8)
    # A single-law tie follows time before chain index.
    x = flat[v.argmin()]
    return int(sum(int(k) << p for p, k in enumerate(x))), left, right


def replay(graph, seed, cost, readout):
    b, q = cost
    n = len(b)
    order = rng(graph, seed, "free162")
    toss = rng(graph, seed, "search")
    norm = max(1, int((abs(b) * 2 + abs(q).sum(0)).sum()) // 2)
    start = toss.integers(0, 2, size=(16, n))
    samples = [start]
    primary = [start]
    late = [start]
    adjacency = [sum(1 << int(j) for j in np.flatnonzero(row)) for row in q]
    for k in range(37):
        free = []
        mask = 0
        for i in order.permutation(n).tolist():
            if not ((mask >> i) & 1):
                mask |= adjacency[i]
                free.append(i)
        x = samples[-1]
        h = b[free] + x @ q[:, free]
        other = readout[0][free] + x @ readout[1][:, free]
        temp = min(0.02, 0.25 / norm) ** ((1 + 3 * k) / 128)
        probability = 1 / (1 + np.exp(np.clip(h / norm / temp, -700, 700)))
        bits = toss.random(h.shape) < probability
        y = x.copy()
        y[:, free] = bits
        samples.append(y)
        for pool, gradient in ((primary, h), (late, other)):
            r = x.copy()
            r[:, free] = np.where(gradient == 0, bits, gradient < 0)
            pool.append(r)
    codes = np.vstack(samples) @ (1 << np.arange(n))
    trace = hashlib.sha256(codes.astype("<u4").tobytes()).hexdigest()
    return (
        best_of(primary, cost),
        best_of(late, readout),
        best_of(samples, cost)[0],
        trace,
    )


def compare(item):
    graph, g, writers, returns = item
    switched = [g["edges"][i] for i in g["mixed"]]
    memo = {}

    def run(s, m, r):
        key = (s, *(a.tobytes() for p in (m, r) for a in p))
        if key not in memo:
            memo[key] = replay(graph, s, m, r)
        return memo[key]

    total = 0
    for t in TAGS:
        form = models(writers[t], switched, g["n"])
        if form is None:
            continue
        raw, rev, base, change = form
        for seed in SEEDS:
            r = returns[t, seed]
            u = run(seed, raw, raw)
            v = run(seed, rev, rev)
            a = run(seed, base, change)
            b = run(seed, change, base)
            need(
                all(p[3] == r["draws" + str(i)] for i, p in enumerate((u, v, a, b))),
                "streams",
            )
            out = [u[0][0], v[0][0], a[0][0], b[0][0], a[2], b[2], a[1][0], b[1][0]]
            for x, y in ((a[0], b[1]), (a[1], b[0]), (b[1], a[0]), (b[0], a[1])):
                out.append(x[1][1] if x[1][0] <= y[2][0] else y[2][1])
            need(out == [int(r[k]) for k in KEYS], (graph, t, seed, out))
            total += 1
    return total, len(memo)


def check(path, workers):
    with ZipFile(path) as z:
        integrity(z)
        gs = json.loads(z.read("settings.json"))
        writers = {k: {} for k in gs}
        saved = {k: {} for k in gs}
        for r in read(z, "programs"):
            writers[r["graph"]][r["writer"]] = r
        for r in read(z, "answers"):
            saved[r["graph"]][r["writer"], int(r["seed"])] = r
    need(len(gs) == NUM and all(len(v) == 48 for v in saved.values()), "panel")
    todo = [(n, g, writers[n], saved[n]) for n, g in sorted(gs.items())]
    valid = unique = 0
    with ProcessPoolExecutor(workers) as pool:
        for i, (a, b) in enumerate(pool.map(compare, todo), start=1):
            valid += a
            unique += b
            if not i % 96:
                print("RECONSTRUCTED", i, flush=True)
    print("VERIFIED", len(todo), valid, valid * len(KEYS), unique)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    check(a.file, a.workers)
