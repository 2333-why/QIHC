"""Probe missing-row witnesses rather than solutions. Both programs are training inputs."""

import numpy as np
from qihc.generic.bounded import violations
from qihc.experiment_runtime.pbit_control import seed
from experiments.teacher_certificate_v1.oracle import (
    missing,
    ordered,
    discordant,
    make_order,
    verify,
)
from experiments.contract_feedback_v1.archive import require

SEEDS = (101, 211, 307)
ARMS = ("uniform", "heat", "direct_uniform", "direct_heat")
K = 48
STEPS = 31


def forced(row):
    """Return -1 at free bits, else the value entailed by violating this row."""
    a = np.asarray(row["a"], dtype=np.int64)
    lo = np.minimum(0, a)
    hi = np.maximum(0, a)
    rhs = row["rhs"]

    def can(low, high):
        return {"le": high > rhs, "ge": low < rhs, "eq": (low < rhs) | (high > rhs)}[
            row["op"]
        ]

    if not can(lo.sum(), hi.sum()):
        return np.full(len(a), -1, dtype=int)
    l, h = lo.sum() - lo, hi.sum() - hi
    zero = can(l, h)
    one = can(l + a, h + a)
    require(np.all(zero | one), "clamp")
    return np.where(~zero, 1, np.where(~one, 0, -1))


def scoring(d, g, rows, x, selectors):
    a = (violations(d, x)[:, 1:] > 0).sum(1)
    b = (violations(g, x)[:, 1:] > 0)[:, rows]
    missing_count = b.sum(1)
    targets = selectors >= 0
    h = a + missing_count
    h[targets] += 1 - 2 * b[np.flatnonzero(targets), selectors[targets]].astype(int)
    return h, a, b


def probe(d, g, cid, s, arm):
    n = len(d["variables"])
    rows = missing(d, g)
    options = list(range(len(rows)))
    if d["objective"] != g["objective"] or not options:
        options.append(-1)
    directed = arm.startswith("direct")
    heat = arm.endswith("heat")
    sel = np.full(K, -1, dtype=int)
    fixed = np.full((K, n), -1, dtype=int)
    if directed:
        targets = np.random.default_rng(seed(cid, s, "targets")).permutation(options)
        sel = np.resize(targets, K)
        for j in np.unique(sel[sel >= 0]):
            fixed[sel == j] = forced(g["constraints"][rows[j]])
    movable = fixed < 0
    active = movable.any(axis=1)
    rnd = np.random.default_rng(seed(cid, s, "states"))
    flip = np.random.default_rng(seed(cid, s, "steps"))
    take = np.random.default_rng(seed(cid, s, "accept"))

    def fresh():
        return np.where(movable, rnd.integers(2, size=(K, n)), fixed)

    joint = []
    witness = {}
    order_changes = d["objective"] != g["objective"]
    xs = fresh()
    temps = np.geomspace(0.5, 0.1, STEPS)
    charge = 0
    for t in range(STEPS + 1):
        if t == 0:
            y = xs
        elif heat:
            index = np.where(movable, flip.random((K, n)), -1).argmax(axis=1)
            y = xs.copy()
            y[np.flatnonzero(active), index[active]] ^= 1
        else:
            y = fresh()
        e, viol, b = scoring(d, g, rows, y, sel)
        charge += len(y)
        # Record proposals before accepting. One first hit for any uniquely implicated row.
        z = b.sum(1)
        if order_changes:
            joint.append(y[(viol == 0) & (z == 0)])
        valid = (viol == 0) & (z == 1)
        if valid.any():
            for idx, v in zip(b[valid].argmax(1), y[valid], strict=True):
                witness.setdefault(rows[idx], v.copy())
        if not t:
            old = e
        elif heat:
            accept = take.random(K) < 1 / (
                1 + np.exp(np.clip((e - old) / temps[t - 1], -700, 700))
            )
            xs[accept] = y[accept]
            old[accept] = e[accept]
    require(charge == 1536, "budget")
    result = [
        dict(
            kind="feasibility",
            x=x.tolist(),
            candidate_feasible=True,
            correct_feasible=False,
        )
        for _, x in sorted(witness.items())
    ]
    if joint:
        both = np.vstack(joint)
        if len(both) > 1:
            pair = discordant(ordered(g, both), ordered(d, both))
            if pair is not None:
                result.append(make_order(g, d, both[pair[0]], both[pair[1]]))
    for card in result:
        verify(d, g, card)
    return dict(
        cards=result,
        states=charge,
        clamped=int((fixed >= 0).sum()),
        targets=len(set(sel.tolist()) - {-1}),
    )
