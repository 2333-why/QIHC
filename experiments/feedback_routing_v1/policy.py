"""Only predicted models, prefix and question text are visible to the router."""

import numpy as np
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import objective, violations
from qihc.generic.solver_baselines.sampling import solve
from qihc.modeling.active_protocol_v2 import compact
from experiments.structure_ablation_v1.methods import js, source
from experiments.witness_lns_v1.methods import compare
from experiments.witness_verifier_v1.evidence import questions

MENU = ("fixed", "continue", "restart", "expand", "split")
DESCRIPTIONS = {
    "fixed": "256 evaluations of greedy local repair (one or two unit moves)",
    "continue": "256 evaluations continuing the current p-bit sampler",
    "restart": "256 evaluations restarting p-bit with new chains, retaining incumbent",
    "expand": "256 evaluations of larger coordinated moves on 2 to 5 variables",
    "split": "128 evaluations restarting p-bit and 128 of local refinement",
}


def key(m, x):
    return (
        float(violations(m, x).sum()),
        float(objective(m, x)) * (1 if m["objective"]["sense"] == "min" else -1),
    )


def refine(m, x, rng, budget, wide):
    lo = np.array([v["lower"] for v in m["variables"]])
    hi = np.array([v["upper"] for v in m["variables"]])
    free = np.flatnonzero(hi > lo)
    sign = 1 if m["objective"]["sense"] == "min" else -1
    if budget % 32 or not len(free):
        raise ValueError("invalid refinement")
    for _ in range(budget // 32):
        batch = np.tile(x, (32, 1))
        for i in range(1, 32):
            k = min(len(free), int(rng.integers(2, 6)) if wide else 1 + i % 2)
            sel = rng.choice(free, k, replace=False)
            vals = batch[i, sel]
            delta = rng.choice([-1, 1], k)
            delta[vals == lo[sel]] = 1
            delta[vals == hi[sel]] = -1
            if wide:
                delta *= rng.integers(1, 4, size=k)
            batch[i, sel] = np.clip(vals + delta, lo[sel], hi[sel])
        order = np.lexsort(
            (
                np.arange(32),
                sign * objective(m, batch),
                violations(m, batch).sum(axis=1),
            )
        )
        x = batch[order[0]].tolist()
    return x


def portfolio(m, ep, cid, s):
    x = ep["prefix"]
    free = any(v["lower"] != v["upper"] for v in m["variables"])
    if not free:
        return dict.fromkeys(MENU, x)
    if ep["prefix_evaluations"] != 1792 or ep["evaluations"] != 2048:
        raise ValueError("wrong budget")

    def restart(n):
        res = solve(
            m,
            "pbit",
            seconds=3600,
            seed=seed(cid, s, "restart", n),
            chains=16,
            max_evaluations=n,
        )
        if res["candidate_evaluations"] != n:
            raise ValueError("restart budget")
        return min([x, res["x"]], key=lambda z: key(m, z))

    return dict(
        zip(
            MENU,
            [
                ep["repaired"],
                ep["raw"],
                restart(256),
                refine(m, x, np.random.default_rng(seed(cid, s, "expand")), 256, True),
                refine(
                    m,
                    restart(128),
                    np.random.default_rng(seed(cid, s, "split")),
                    128,
                    False,
                ),
            ],
            strict=True,
        )
    )


def choose(c, m, x, s, rank):
    rng = np.random.default_rng(seed(c["id"], s, "route"))
    order = rng.permutation(len(MENU)).tolist()
    rand = int(rng.integers(len(MENU)))
    shift = int(rng.integers(1, len(MENU)))
    viol, cost = key(m, x)
    rule = "fixed" if viol else "expand"
    msg = (
        source(c)
        + "\nPredicted model: "
        + js(compact(m))
        + "\nBest assignment after 1792 p-bit evaluations: "
        + js(x)
        + "\nTotal violation and signed minimization cost: "
        + js([viol, cost])
        + "\nChoose how to spend the remaining 256 evaluations to reach a feasible optimum. Account for coupled moves, constraint violations and stagnation risk. Reply with the digit only.\n"
    )
    logits = np.zeros(len(MENU))
    for ids in (order, order[::-1]):
        z = rank(
            msg + js({i: DESCRIPTIONS[MENU[j]] for i, j in enumerate(ids)}), len(MENU)
        )
        if z is None:
            return dict(
                status="overflow",
                choices=dict.fromkeys(["llm", "rule", "random", "shuffled"], "fixed"),
            )
        logits[ids] += z
    pick = int(logits.argmax())
    return dict(
        status="ranked",
        logits=logits.tolist(),
        choices=dict(
            llm=MENU[pick],
            rule=rule,
            random=MENU[rand],
            shuffled=MENU[(pick + shift) % len(MENU)],
        ),
    )


def train_pair(row):
    c, a, b = row["case"], row["candidate"], row["gold"]
    if a is None or a["variables"] != b["variables"]:
        return
    pool = list(
        dict.fromkeys(
            tuple(q[k])
            for q in row["cards"]
            for k in ("x", "y")
            if q.get(k) is not None
        )
    )
    qs = questions([a, b], pool, c["id"], limit=3)
    if not qs:
        return
    prompts = []

    def collect(t, n):
        prompts.append(t)
        return [0.0, 0.0]

    compare(c, a, b, qs, "witness", collect)
    return dict(id=c["id"], prompts=prompts, labels=[1, 0])


def feedback(r, rank):
    actions = {}
    margins = {}
    for k in ("text", "witness", "swapped"):
        if r["b"] is None:
            z = None
        elif k != "text" and not r["questions"]:
            z = margins["text"]
        else:
            z = compare(r["case"], r["a"], r["b"], r["questions"], k, rank)
        margins[k] = z
        actions[k] = int(z is not None and sum(z) > 0)
    return dict(actions=actions, margins=margins)
