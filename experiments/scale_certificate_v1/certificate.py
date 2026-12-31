"""Check a separable upper bound using Python integers, independently of the LP.

F = sum l_i x_i - sum r_ij x_i x_j is the *uncorrected* objective.
The original problem maximizes the unweighted number of crossing edges C.
One assignment attaining F0 on the base graph gives k F0 on any k-lift.
An optimum also admits no positive single-spin move. Every multiplier
below is nonnegative, except the messages which cancel identically.
"""

import json
from math import gcd

from experiments.scale_transfer_v1.audit import check, pinned_inputs
from experiments.scale_matched_v1.audit import unique

D = 10**6
TYPES = ("score", "stationary")


def drafts(src):
    base = pinned_inputs(src)
    raw = unique(
        (r for r in src.rows("prospective_programs") if r["writer"] == "continued"),
        lambda r: r["graph"],
    )
    check(set(raw) == set(base), "graph set")
    for t in sorted(base):
        n, _, weights = base[t]
        p = json.loads(raw[t]["program"])
        o = p["objective"]
        l = o["linear"]
        check(
            o["sense"] == "max" and len(l) == n and all(type(x) is int for x in l),
            "unary",
        )
        check(not p["constraints"] and len(p["variables"]) == n, "cut form")
        check(all(type(z) is int for key in o["quadratic"] for z in key), "pairs")
        edges = sorted((int(i), int(j), int(2 * r)) for (i, j), r in weights.items())
        yield t, (l, edges)


def thresholds(data):
    linear, edges = data
    step = [0] * len(linear)
    for i, j, r in edges:
        check(i < j and r > 0, "positive cut coefficient")
        step[i] = gcd(step[i], r)
        step[j] = gcd(step[j], r)
    units = [g or 1 for g in step]
    # Neighbor sums must be multiples of the incident gcd. For x_i=0 they
    # are at least the rounded-up field. For x_i=1 they are at most floor.
    low = [-((-l) // g) * g for l, g in zip(linear, units)]
    high = [(l // g) * g for l, g in zip(linear, units)]
    return low, high


def value(data, mask):
    linear, edges = data
    check(type(mask) is int and 0 <= mask < (1 << len(linear)), "mask")
    x = [(mask >> i) & 1 for i in range(len(linear))]
    return sum(l * b for l, b in zip(linear, x)) - sum(
        r * x[i] * x[j] for i, j, r in edges
    )


def bound(data, mask, params, mode):
    """The integer numerator U bounds D times the lifted true cut divided by k."""
    linear, edges = data
    n = len(linear)
    low, high = thresholds(data)
    check(
        len(params) == 1 + 2 * n + 2 * len(edges)
        and all(type(z) is int for z in params),
        "coefficients",
    )
    lam = params[0]
    alpha, beta = params[1 : n + 1], params[n + 1 : 2 * n + 1]
    check(min([lam, *alpha, *beta]) >= 0, "multiplier sign")
    check(
        mode in TYPES and (mode == "stationary" or not any(alpha + beta)), "multipliers"
    )
    residual = [lam * b for b in linear]
    total = -lam * value(data, mask)
    added = iter(params[2 * n + 1 :])
    for i, j, r in edges:
        ai, aj = next(added), next(added)
        residual[i] -= ai
        residual[j] -= aj

        # Evaluate all four endpoint states directly. This implementation
        # intentionally does not construct or solve a linear program.
        def factor(u, v):
            reward = D * int(u != v) - lam * r * u * v
            a = r * v * (alpha[i] * (1 - u) - beta[i] * u)
            b = r * u * (alpha[j] * (1 - v) - beta[j] * v)
            return reward + a + b + ai * u + aj * v

        total += max(factor(u, v) for u in (0, 1) for v in (0, 1))
    for i in range(n):
        total += max(-alpha[i] * low[i], residual[i] + beta[i] * high[i])
    check(total >= 0, "negative ceiling")
    return min(total, D * len(edges))
