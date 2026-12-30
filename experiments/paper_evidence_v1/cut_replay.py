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
    return history


def best_fixed_cut(history, n, edges):
    """Exact maximum of the original cut across the visited boundaries.

    If a true edge was left out of the draft, a free block can contain
    both endpoints. Branch on an endpoint until the remaining free set
    is independent under the true graph. A separate optimum is computed
    at each boundary. No candidate enters the sampling process.
    """
    low, high = [
        z.ravel() for z in history[16:].reshape(37, 4, 16).transpose(1, 0, 2)[:2]
    ]
    shifts = np.arange(n)
    base = (low[:, None] >> shifts) & 1
    available = ((low ^ high)[:, None] >> shifts) & 1
    adj = np.zeros((n, n), dtype=np.int64)
    for i, j in edges:
        adj[i, j] = adj[j, i] = 1
    degrees = adj.sum(axis=0)

    def maximize(z, free):
        active = (free @ adj) * free
        needs_split = active.any(axis=1)
        value = -1
        if not needs_split.all():
            done = ~needs_split
            x = z[done]
            x = x | (free[done] * ((2 * (x @ adj)) < degrees))
            value = int(((degrees - x @ adj) * x).sum(1).max())
        if needs_split.any():
            x, left = z[needs_split], free[needs_split]
            branch = active[needs_split].argmax(axis=1)
            ix = np.arange(len(x)), branch
            left[ix] = 0
            value = max(value, maximize(x, left))
            x[ix] = 1
            value = max(value, maximize(x, left))
        return value

    return maximize(base, available)


def weight_error(draft, pairs):
    from collections import Counter

    weights = Counter()
    for i, j, v in draft[3]:
        weights[min(i, j), max(i, j)] += v * (1 if draft[1] == "min" else -1) / 2
    radius = sum(abs(int(e in pairs) - weights[e]) for e in pairs | set(weights))
    return weights, radius


def new_panel(t):
    """Check all 19 original and repeat seeds, including the equality cases."""
    from .verify import index
    from .questions import fields, payload_of, solve
    from collections import Counter

    cases = index(t("new_requests"), "id")
    programs = index(t("new_programs", stage="fresh"), "id")
    paths = index(t("field_paths", panel="new"), "id", "seed")
    upper = index(t("face_paths", panel="new"), "id", "seed")
    check(paths.keys() == upper.keys() and len(paths) == 1368, "all New cuts")
    goals = {}
    done = unavailable = 0
    gaps = []
    lost = []
    for key, r in upper.items():
        cid, seed = key
        f = paths[key]
        request = cases[cid,]
        q = programs[cid,]
        models = [
            fields(json.loads(q[k] or q["draft"])) for k in ("draft", "corrected")
        ]
        if models[0] is None:
            check(r["valid"] == "0", "failure retained")
            unavailable += 1
            continue
        n = int(request["n"])
        payload = payload_of(request["question"])
        if cid not in goals:
            goals[cid] = solve("MAXCUT", n, payload)
        targets = goals[cid]
        recorded, _, z, cm = trajectory(r["graph"], int(seed), models)
        check(all(v == int(f[k + "_first"]) for k, v in recorded.items()), "New record")
        bounds, w = oracle(targets, z, cm, recorded["native"])
        check(all(v == int(r[k]) for k, v in bounds.items()), "New upper bounds")
        check(bool(w) == bool(r["step"]), "New witness")
        if w:
            check(all(int(r[k]) == v for k, v in w.items()), "winning boundary")
        pairs = {tuple(e) for e in payload["undirected edges"]}
        weights, radius = weight_error(models[0], pairs)
        missing = {e for e in pairs if not weights[e]}
        best = best_fixed_cut(z, n, pairs)
        predicted = recorded["native"]
        actual = sum(((predicted >> i) ^ (predicted >> j)) & 1 for i, j in pairs)
        check(
            actual == int(f["native_first_cut"])
            and (best == int(f["target"])) == bool(bounds["faces"]),
            "cut value",
        )
        check(0 <= best - actual <= radius, "interaction loss bound")
        if best == int(f["target"]) and best > actual:
            blocks = z[16:].reshape(37, 4, 16)
            low = blocks[:, 0].ravel()
            free = low ^ blocks[:, 1].ravel()
            feasible = {m for m in targets if (((low ^ m) & ~free) == 0).any()}
            gaps.append((cid, int(seed), best, actual, len(feasible)))
            if missing:
                check(
                    missing == {(9, 11)} and best - actual == radius == 1,
                    "one lost edge",
                )

                def crosses(x):
                    return (x >> 9 ^ x >> 11) & 1

                check(
                    len(targets) == 152
                    and sum(map(crosses, targets)) == 128
                    and all(map(crosses, feasible))
                    and not crosses(predicted),
                    "equality witness",
                )
            else:
                check(
                    set(weights) == pairs and all(w == -1 for w in weights.values()),
                    "reversed signs",
                )
        if best != actual:
            lost.append((best - actual, radius))
        done += 1
    check((done, unavailable) == (1349, 19), "19 streams for 72 cuts")
    check(
        sorted(gaps)
        == [
            ("n3-27-12", 198102, 27, 26, 18),
            ("n3-27-12", 198113, 27, 26, 16),
            ("n3-27-17", 198102, 36, 0, 4),
            ("n3-27-17", 198116, 36, 0, 4),
        ],
        "four gaps",
    )
    print(
        "Verified New paths",
        done,
        "unavailable",
        unavailable,
        "positive loss counts (loss, bound)",
        dict(Counter(lost)),
    )


def replay(t):
    inputs, programs, rows, _ = tables(t)
    done = skipped = 0
    diagnostics = {k: [0, 0, 0] for k in WRITERS}
    check((len(inputs), len(programs), len(rows)) == (72, 144, 2304), "sample size")
    for j, ((gid,), question) in enumerate(inputs.items(), 1):
        g = graph(question)
        for tag in WRITERS:
            models = writer(programs[gid, tag], g, question["question"])
            pairs = {(i, j) for i, j, _ in g[1][3]}
            if models[0]:
                _, radius = weight_error(models[0], pairs)
            for seed in SEEDS:
                r = rows[gid, tag, str(seed)]
                check_path(r, g, models)
                if not models[0]:
                    skipped += 1
                    continue
                z = verify(r, models, g[2])
                target = int(question["opt"])
                # The mask test already certifies the exact optimum when possible.
                best = target if int(r["faces"]) else best_fixed_cut(z, g[0], pairs)
                loss = best - int(r["native_cut"])
                check(
                    0 <= loss <= radius and (best == target) == bool(int(r["faces"])),
                    "prospective interaction error bound",
                )
                values = diagnostics[tag]
                values[0] += target - best
                values[1] += loss
                values[2] += int(loss > 0)
                done += 1
        if j % 18 == 0:
            print("Replay", j, "of 72", flush=True)
    print(
        "Cut gaps on usable programs (outside blocks, within blocks, positive within)",
        diagnostics,
    )
    print(
        "Verified paired paths", done, "unavailable", skipped, "block draws", done * 592
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    t = Tables(parser.parse_args().path)
    try:
        if "new_programs.csv" in t.manifest and "face_paths.csv" in t.manifest:
            new_panel(t)
        if "prospective_paths.csv" in t.manifest:
            replay(t)
    finally:
        t.close()
