"""One short online trial per action, one budget decision, then six batches."""

import numpy as np
from qihc.generic.bounded import violations, objective
from qihc.experiment_runtime.pbit_control import seed
from experiments.structure_ablation_v1.methods import js, source
from qihc.modeling.active_protocol_v2 import compact

OPS = ("local", "swap", "triple", "wide")
LABELS = (
    "one or two unit changes",
    "increase one and decrease another by one",
    "three simultaneous unit changes",
    "two to five changes of up to three units",
)
MODES = ("blind", "real", "swapped")


def batch(m, x, cid, s, j, t, size):
    rng = np.random.default_rng(seed(cid, s, "probe141", j, t))
    lo = np.array([v["lower"] for v in m["variables"]])
    hi = np.array([v["upper"] for v in m["variables"]])
    x = np.array(x, dtype=int)
    free = np.flatnonzero(hi > lo)
    up = np.flatnonzero(x < hi)
    down = np.flatnonzero(x > lo)
    states = np.tile(x, (size, 1))
    for i in range(1, size):
        if j == 1 and len(up) and len(down):
            a = rng.choice(up)
            other = down[down != a]
            if len(other):
                states[i, a] += 1
                states[i, rng.choice(other)] -= 1
                continue
        k = min(len(free), (1 + i % 2, 2, 3, int(rng.integers(2, 6)))[j])
        ix = rng.choice(free, k, replace=False)
        d = rng.choice([-1, 1], k)
        d[x[ix] == lo[ix]] = 1
        d[x[ix] == hi[ix]] = -1
        if j == 3:
            d *= rng.integers(1, 4, k)
        states[i, ix] = np.clip(x[ix] + d, lo[ix], hi[ix])
    v = violations(m, states).sum(axis=1)
    f = objective(m, states) * (1 if m["objective"]["sense"] == "min" else -1)
    i = np.lexsort((np.arange(size), f, v))[0]
    return states[i].tolist(), dict(
        violation=float(v[i]),
        cost=float(f[i]),
        feasible=int((v[1:] == 0).sum()),
        improving=int(((v < v[0]) | ((v == v[0]) & (f < f[0]))).sum()),
    )


def trial(m, x, cid, s):
    if all(v["lower"] == v["upper"] for v in m["variables"]):
        return
    trials = [batch(m, x, cid, s, j, 0, 16) for j in range(4)]
    cards = [r[1] for r in trials]
    best = min(
        range(4),
        key=lambda j: (
            cards[j]["violation"],
            cards[j]["cost"],
            -cards[j]["improving"],
            j,
        ),
    )
    return dict(start=trials[best][0], cards=cards, rule=best)


def finish(m, p, cid, s, op):
    x = p["start"]
    for t in range(1, 7):
        j = (t - 1) % 4 if op == "cycle" else op
        x, _ = batch(m, x, cid, s, j, t, 32)
    return x


def choose(c, m, x, s, p, rank):
    rng = np.random.default_rng(seed(c["id"], s, "order141"))
    order = rng.permutation(4).tolist()
    actions = dict(rule=p["rule"], random=int(rng.integers(4)))
    values = {}
    stem = (
        source(c)
        + "\nPredicted model: "
        + js(compact(m))
        + "\nBefore probes: "
        + js(x)
        + "\nShared incumbent after probes: "
        + js(p["start"])
        + "\nPick one operator for six batches of 32 moves to reach a feasible optimum. Each probe tests 15 moves from the original point. Statistics are best violation and signed cost (lower is better), feasible count and improving count. A swap falls back to a pair if impossible. Reply with the operator digit only.\n"
    )
    for mode in MODES:
        total = np.zeros(4)
        for ids in (order, order[::-1]):
            options = {
                i: dict(
                    operator=LABELS[j],
                    probe=(
                        None
                        if mode == "blind"
                        else p["cards"][(j + int(mode == "swapped")) % 4]
                    ),
                )
                for i, j in enumerate(ids)
            }
            z = rank(stem + js(options), 4)
            if z is None:
                total = None
                break
            total[ids] += z
        values[mode] = None if total is None else total.tolist()
        actions[mode] = 0 if total is None else int(total.argmax())
    return dict(actions=actions, logits=values)
