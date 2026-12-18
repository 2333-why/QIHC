"""Only source text, predicted formulations and search states enter decisions."""

import itertools
import math
import numpy as np
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import violations, objective
from qihc.modeling.active_protocol_v2 import compact
from experiments.structure_ablation_v1.methods import js, source
from experiments.witness_verifier_v1.evidence import questions, prompt
from experiments.sampler_transfer_v1.search import endpoints

FEEDBACK = ("base", "alternate", "text", "witness", "swapped", "blind")
SEARCH = ("raw", "fixed", "rule", "random", "shuffled", "llm")


def witness_pool(a, b, cid, ep):
    """One matched search per draft, then at most 128 distinct interventions."""
    rng = np.random.default_rng(seed(cid, "separate"))
    pool = {}
    anchors = []
    for m, r in ((a, ep), (b, endpoints(b, "pbit", cid, 17))):
        bounds = m["variables"]
        lo = [v["lower"] for v in bounds]
        hi = [v["upper"] for v in bounds]
        for x in (r["repaired"], r["raw"], r["prefix"], lo, hi):
            pool[tuple(x)] = None
            anchors.append((x, lo, hi))
    for _ in range(160):
        x, lo, hi = anchors[int(rng.integers(len(anchors)))]
        y = x.copy()
        for i in rng.choice(
            len(x), size=min(len(x), int(rng.integers(1, 4))), replace=False
        ):
            y[i] = int(
                rng.choice([lo[i], hi[i], max(lo[i], x[i] - 1), min(hi[i], x[i] + 1)])
            )
        pool[tuple(y)] = None
        if len(pool) >= 128:
            break
    return questions([a, b], list(pool), cid, limit=3)


def compare(c, a, b, qs, mode, rank):
    # Counterbalance candidate ordering, including the corresponding answer columns.
    margins = []
    for rev in (False, True):
        models = (b, a) if rev else (a, b)
        cards = []
        if mode != "text":
            for q in qs:
                answers = [q["left"], q["right"]]
                if rev != (mode == "swapped"):
                    answers.reverse()
                cards.append(
                    dict(
                        x=q["x"],
                        y=q["y"],
                        test=(
                            "x feasible"
                            if q["y"] is None
                            else "x strictly better than y assuming both feasible"
                        ),
                        answers=answers,
                    )
                )
        msg = (
            source(c)
            + "\nSelect the better mathematical model of the ORIGINAL problem. Compare domains, constraints and objective. Sparse indices start at zero. Check the diagnostic questions against the text yourself. Reported answers are predictions in model order (1 yes, 0 no), not truth.\n"
            + js([compact(m) for m in models])
            + "\nDiagnostics: "
            + js(cards)
            + "\nReply with a single digit, 0 for the first model or 1 for the second."
        )
        z = rank(msg, 2)
        if z is None:
            return None
        margins.append((z[1] - z[0]) * (-1 if rev else 1))
    return margins


def verify_drafts(row, rank):
    a, b, c = row["a"], row["b"], row["case"]
    qs = row["questions"]
    actions = {k: 0 for k in FEEDBACK}
    scores = {}
    if b is not None:
        actions["alternate"] = 1
        for mode in ("text", "witness", "swapped"):
            if not qs and mode != "text":
                actions[mode] = actions["text"]
                continue
            z = scores[mode] = compare(c, a, b, qs, mode, rank)
            actions[mode] = int(z is not None and sum(z) > 0)
        votes = []
        for q in qs:
            # Label agreement without showing either model, as a diagnostic.
            z = rank(prompt(c, q["x"], q["y"]), 2)
            if z is not None:
                votes.append(z[q["right"]] - z[q["left"]])
        scores["blind"] = votes
        actions["blind"] = int(sum(votes) > 0)
    return dict(actions=actions, scores=scores)


def blocks(m, x, cid, s):
    """Active constraints, objective coupling, local window and random subsets."""
    rng = np.random.default_rng(seed(cid, s, "blocks"))
    n = len(x)
    free = [i for i, v in enumerate(m["variables"]) if v["lower"] != v["upper"]]
    if len(free) < 3:
        return []
    k = min(8, max(2, math.ceil(len(free) / 2)))
    w = np.zeros((n, n))
    weight = np.zeros(n)
    for r in m["constraints"]:
        a = np.array(r["a"])
        delta = a @ x - r["rhs"]
        wrong = (
            (r["op"] == "eq" and delta != 0)
            or (r["op"] == "le" and delta > 0)
            or (r["op"] == "ge" and delta < 0)
        )
        ix = np.flatnonzero(a)
        v = (10 if wrong else 4 if delta == 0 else 0.1) / max(len(ix), 1)
        weight[ix] += v
        w[np.ix_(ix, ix)] += v
    g = np.array(m["objective"]["linear"], dtype=float)
    for i, j, coeff in m["objective"]["quadratic"]:
        g[i] += coeff * x[j]
        g[j] += coeff * x[i]
        w[i, j] += 1
        w[j, i] += 1
    sign = 1 if m["objective"]["sense"] == "min" else -1
    gain = [
        max(sign * g[i] * (x[i] - v["lower"]), sign * g[i] * (x[i] - v["upper"]))
        for i, v in enumerate(m["variables"])
    ]
    tight = sorted(free, key=lambda i: (-weight[i], -gain[i], i))
    obj = sorted(free, key=lambda i: (-gain[i], -weight[i], i))
    pool = []

    def add(ids):
        z = sorted(int(i) for i in ids[:k])
        if z not in pool:
            pool.append(z)

    add(tight)
    add(obj)
    for i in (tight[0], obj[0]):
        add(
            [i]
            + sorted(
                [j for j in free if j != i], key=lambda j: (-w[i, j], -weight[j], j)
            )
        )
    offset = int(rng.integers(len(free)))
    add(free[offset:] + free[:offset])
    for _ in range(20):
        if len(pool) >= 8:
            break
        add(rng.permutation(free))
    return pool


def control(c, m, x, s, rank):
    sets = blocks(m, x, c["id"], s)
    if len(sets) < 2:
        return dict(sets=sets, choices={}, status="fallback")
    rng = np.random.default_rng(seed(c["id"], s, "order"))
    order = rng.permutation(len(sets)).tolist()
    logits = np.zeros(len(sets))
    msg = (
        source(c)
        + "\nModel: "
        + js(compact(m))
        + "\nIncumbent: "
        + js(x)
        + "\nRelease one entire block of variables and freeze all others. Choose the block allowing the best feasible improvement by coordinated moves. Consider tight constraints, exchange partners, and objective. Reply with only the digit indexing the block.\n"
    )
    for ids in (order, order[::-1]):
        z = rank(msg + js({j: sets[i] for j, i in enumerate(ids)}), len(ids))
        if z is None:
            return dict(sets=sets, choices={}, status="overflow")
        logits[ids] += z
    choice = int(np.argmax(logits))
    shift = int(rng.integers(1, len(sets)))
    return dict(
        sets=sets,
        choices=dict(
            rule=0,
            random=int(rng.integers(len(sets))),
            llm=choice,
            shuffled=(choice + shift) % len(sets),
        ),
        logits=logits.tolist(),
        status="ranked",
    )


def repair(m, x, block, cid, s):
    """Freeze the complement and optimize a finite subgrid in a single batch."""
    rng = np.random.default_rng(seed(cid, s, "grid", block))
    opts = []
    for i in block:
        v = m["variables"][i]
        lo, hi = v["lower"], v["upper"]
        if hi - lo <= 15:
            vals = list(range(lo, hi + 1))
        else:
            vals = [
                lo,
                hi,
                x[i] - 1,
                x[i] + 1,
                x[i] - 2,
                x[i] + 2,
                *np.linspace(lo, hi, 9, dtype=int).tolist(),
            ]
            vals += rng.integers(lo, hi + 1, size=8).tolist()
        opts.append(list(dict.fromkeys([x[i]] + [u for u in vals if lo <= u <= hi])))
    size = math.prod(map(len, opts))
    if size <= 256:
        grid = list(itertools.product(*opts))
    else:
        # Make sure that the incumbent and local single-coordinate moves are available.
        base = tuple(x[i] for i in block)
        unique = {base: None}
        for j, vals in enumerate(opts):
            for u in sorted(vals[1:], key=lambda v: abs(v - base[j]))[:2]:
                unique[base[:j] + (u,) + base[j + 1 :]] = None
        for z in zip(*(rng.choice(vals, 512) for vals in opts)):
            unique[z] = None
            if len(unique) == 256:
                break
        grid = list(unique)
    count = len(grid)
    batch = np.tile(np.asarray(x, dtype=int), (256, 1))
    # Pad short grids with the incumbent; record unique evaluations explicitly.
    batch[:count, block] = np.asarray(grid)
    v = violations(m, batch).sum(axis=1)
    cost = objective(m, batch) * (1 if m["objective"]["sense"] == "min" else -1)
    best = np.lexsort((np.arange(256), cost, v))[0]
    return dict(
        x=batch[best].tolist(),
        charged=256,
        distinct=count,
        exhaustive=count == size
        and all(
            m["variables"][i]["upper"] - m["variables"][i]["lower"] <= 15 for i in block
        ),
    )
