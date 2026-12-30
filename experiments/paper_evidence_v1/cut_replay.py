"""Replay every fixed-chain comparison from the four public prospective CSVs.

This module uses NumPy and the standard library, without the experiment runtime,
saved candidate pools, solver package, model weights or references at inference.
"""

import argparse
import hashlib
import json

import numpy as np

from .cuts import SEEDS, WRITERS, tables, graph, writer, check_path, SIGNATURES
from .verify import check, Tables


def stream(graph_id, seed, purpose):
    message = json.dumps((graph_id, seed, purpose)).encode()
    integer = int.from_bytes(hashlib.sha256(message).digest()[:4], "big")
    return np.random.default_rng(integer)


def form(model):
    cols, sense, linear, terms, rows, logic = model
    n = len(cols)
    check(sense in ("min", "max") and not rows and not logic, "unconstrained block")
    b = np.array(linear, dtype=np.float64)
    q = np.zeros((n, n), dtype=np.float64)
    for i, j, w in terms:
        if i == j:
            b[i] += w
        else:
            q[i, j] += w
            q[j, i] += w
    scale = max(1, sum(map(abs, linear)) + sum(abs(w) for _, _, w in terms))
    direction = 1 if sense == "min" else -1
    return direction * b, direction * q, scale


def costs(energy, x):
    b, q, _ = energy
    return (x * (2 * b + x @ q)).sum(axis=1)


def bits_to_code(x):
    return (x @ (1 << np.arange(x.shape[1]))).astype("<u4")


def digest(points):
    return hashlib.sha256(bits_to_code(points).tobytes()).hexdigest()


def trajectory(graph_id, seed, models):
    """Return two readouts of exactly the same draws, with no graph or goals."""
    scores = [form(m) for m in models]
    b, q, scale = scores[0]
    n = len(b)
    check(np.array_equal(q != 0, scores[1][1] != 0), "preserved interactions")
    adjacency = [set(np.flatnonzero(row)) for row in q]
    perm = stream(graph_id, seed, "free162")
    toss = stream(graph_id, seed, "search")
    x = toss.integers(0, 2, (16, n))
    start = x.copy()
    history = np.empty((37, 4, 16, n), dtype=np.int64)
    replacement = np.empty((37, 16, n), dtype=np.int64)
    for step in range(37):
        forbidden = set()
        free = []
        for j in perm.permutation(n):
            if j not in forbidden:
                forbidden.update(adjacency[j])
                free.append(j)
        check(len(free) > 0 and not q[np.ix_(free, free)].any(), "independent bits")
        low, high = x.copy(), x.copy()
        low[:, free] = 0
        high[:, free] = 1
        gradients = [
            (offset + low @ coupling)[:, free] for offset, coupling, _ in scores
        ]
        temp = min(0.02, 1 / (4 * scale)) ** ((16 + step * 48) / 2048)
        logits = np.clip(gradients[0] / scale / temp, -700, 700)
        sampled = toss.random((16, len(free))) < 1 / (1 + np.exp(logits))
        x = low.copy()
        x[:, free] = sampled
        answers = []
        for field in gradients:
            candidate = low.copy()
            candidate[:, free] = (field < 0) | ((field == 0) & sampled)
            answers.append(candidate)
        history[step] = low, high, answers[0], x
        replacement[step] = answers[1]

    def paid(records):
        blocks = history[:, :3].copy()
        blocks[:, 2] = records
        return np.vstack((start, blocks.reshape(-1, n)))

    def readout(energy, records):
        x = np.vstack((start, records.reshape(-1, n)))
        return x[costs(energy, x).argmin()]

    a = paid(history[:, 2])
    y = paid(replacement)
    raw = readout(scores[0], history[:, 2])
    native = readout(scores[1], replacement)
    late_pool = np.vstack((raw, a))
    late = late_pool[costs(scores[1], late_pool).argmin()]
    full = np.vstack((start, history.reshape(-1, n)))
    check(len(a) == len(y) == 1792 and len(full) == 2384, "prefix counts")
    recorded = dict(
        zip(
            ("raw", "late", "native"),
            map(int, bits_to_code(np.stack((raw, late, native)))),
            strict=True,
        )
    )
    hashes = dict(zip(SIGNATURES, (digest(a), digest(y), digest(full)), strict=True))
    return (
        recorded,
        hashes,
        bits_to_code(full),
        bits_to_code(replacement.reshape(-1, n)),
    )


def oracle(goals, history, completions, chosen):
    """Test all orders by checking agreement outside the sampled changes."""
    goals = np.asarray(sorted(goals), dtype=np.uint32)
    lo, hi, previous, draw = [
        v.ravel() for v in history[16:].reshape(37, 4, 16).transpose(1, 0, 2)
    ]
    old = np.concatenate((history[:16], draw[:-16]))
    changed = old ^ draw
    free = lo ^ hi
    check(np.all((changed & ~free) == 0), "transition scope")
    explicit = bool(np.isin(history, goals).any())
    target_delta = old[:, None] ^ goals[None, :]
    orders = explicit or bool(np.any((target_delta & ~changed[:, None]) == 0))
    faces = bool(np.any((target_delta & ~free[:, None]) == 0))
    witness = None
    if chosen in goals and not orders:
        where = np.flatnonzero(completions == chosen)
        check(len(where) > 0, "winning update")
        j = int(where[0])
        witness = dict(
            step=j // 16 + 1,
            chain=j % 16,
            start=int(old[j]),
            draw=int(draw[j]),
            low=int(lo[j]),
            high=int(hi[j]),
            prior=int(previous[j]),
            unsampled=(int(old[j]) ^ chosen) & ~int(changed[j]),
        )
    return dict(explicit=int(explicit), orders=int(orders), faces=int(faces)), witness


def verify(r, models, goals):
    masks, hashes, history, completions = trajectory(r["graph"], int(r["seed"]), models)
    check(all(r[k] == v for k, v in hashes.items()), "prefix fingerprints")
    check(all(int(r[k + "_mask"]) == v for k, v in masks.items()), "frozen decisions")
    bounds, w = oracle(goals, history, completions, masks["native"])
    check(all(int(r[k]) == v for k, v in bounds.items()), "attainable candidates")
    check(json.loads(r["witness"]) == w, "unsampled bit witness")


def replay(t):
    inputs, programs, rows, _ = tables(t)
    done = skipped = 0
    check((len(inputs), len(programs), len(rows)) == (72, 144, 2304), "sample size")
    for j, ((gid,), question) in enumerate(inputs.items(), 1):
        g = graph(question)
        for tag in WRITERS:
            models = writer(programs[gid, tag], g, question["question"])
            for seed in SEEDS:
                r = rows[gid, tag, str(seed)]
                check_path(r, g, models)
                if not models[0]:
                    skipped += 1
                    continue
                verify(r, models, g[2])
                done += 1
        if j % 18 == 0:
            print("Replay", j, "of 72", flush=True)
    print(
        "Verified paired paths", done, "unavailable", skipped, "block draws", done * 592
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    t = Tables(parser.parse_args().path)
    try:
        replay(t)
    finally:
        t.close()
