"""Fractional capacity prices yield independent Bernoulli fields.
The capacity is enforced at readout. No task or reference is an input."""

from time import perf_counter
from fractions import Fraction
import numpy as np
from experiments.capacity_readout_v1.capacity import applies, coeff, combined, splits
from experiments.blind_transfer_v1.common import require
from qihc.experiment_runtime.pbit_control import seed

CONTROLS = ("greedy", "uniform", "zero", "shift", "perturb", "best")
ALL = ("priced", "one", *CONTROLS)


def start(w, p, cap):
    order = sorted(range(len(w)), key=lambda i: Fraction(-int(p[i]), int(w[i])))
    g = np.zeros(len(w), np.int8)
    remainder = cap
    pivot = None
    for i in order:
        if w[i] <= remainder:
            g[i] = 1
            remainder -= int(w[i])
        elif pivot is None:
            pivot = i
    if pivot is None:
        return g, p.astype(float), 0.0
    # Computing the numerator in integer arithmetic preserves all exact ties.
    b = w[pivot]
    a = p[pivot]
    field = (p * b - w * a) / float(b)
    price = float(a / b)
    return g, field, price


def independent(u, g, field, p, kind):
    if kind == "uniform":
        return (u < 0.5).reshape(-1, len(g)).astype(np.int8)
    if kind == "perturb":
        q = np.geomspace(0.5, 0.01, 112)[:, None, None]
        return ((u < q) ^ g).reshape(-1, len(g)).astype(np.int8)
    require(kind in ("zero", "shift", "priced"), "unknown field")
    f = p if kind == "zero" else np.roll(field, 1) if kind == "shift" else field
    t = np.geomspace(0.5, 0.0005, 112)[:, None, None] * max(1, int(p.max()))
    prob = 1 / (1 + np.exp(np.clip(-f / t, -700, 700)))
    return (u < prob).reshape(-1, len(g)).astype(np.int8)


def retained(pool, g, w, p, cap):
    vals = np.where(pool @ w <= cap, pool @ p, -1)
    j = int(vals.argmax())
    if vals[j] > g @ p:
        return pool[j].tolist()
    return g.tolist()


def solve(m, cid, s, backup=None):
    if not applies(m):
        return dict(selected=False, time={}, solutions=dict.fromkeys(ALL, backup))
    w, p, cap = coeff(m)
    t = perf_counter()
    g, field, price = start(w, p, cap)
    costs = dict(anchor=perf_counter() - t)
    require(g @ w <= cap, "initial point")
    dual = price * cap + sum(np.maximum(field, 0))
    answers = dict(greedy=g.tolist())
    t = perf_counter()
    u = np.random.default_rng(seed(cid, s, "price-draw")).random((112, 16, len(w)))
    masks = splits(len(w), cid, s)
    costs["common"] = perf_counter() - t
    for kind in ("priced", "uniform", "zero", "shift", "perturb"):
        t = perf_counter()
        pool = independent(u, g, field, p, kind).reshape(1792, len(w))
        costs[kind + "_draw"] = perf_counter() - t
        t = perf_counter()
        z, one = combined(pool, g, w, p, cap, masks)
        costs[kind + "_read"] = perf_counter() - t
        answers[kind] = z
        if kind == "priced":
            answers["one"] = one
            answers["best"] = retained(pool, g, w, p, cap)
    require(set(answers) == set(ALL), "all arms")
    for v in answers.values():
        require(
            np.dot(v, w) <= cap and g @ p <= np.dot(v, p) <= dual + 1e-6,
            "feasible and bounded",
        )
    require(
        np.dot(answers["priced"], p)
        >= np.dot(answers["one"], p)
        >= np.dot(answers["best"], p),
        "nested readout",
    )
    return dict(
        selected=True, time=costs, solutions=answers, price=price, upper=float(dual)
    )
