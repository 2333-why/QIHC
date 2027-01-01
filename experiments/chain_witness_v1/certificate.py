"""Integer certificates for every optimum of a draft on every wiring of a lift.

All coefficients use maximization units. No binary optimizer needs to be
trusted for the bound: a feasible assignment and the local tables suffice.
"""

from itertools import product
from math import gcd
from collections import defaultdict

D = 10**6
LIMIT = 14


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def reward(program):
    if program is None:
        return None
    variables, sense, linear, pairs, rows, logic = program
    n = len(variables)
    need(not rows and not logic and sense in ("min", "max"), "domain")
    a = 1 if sense == "max" else -1
    b = [a * l for l in linear]
    terms = defaultdict(int)
    for i, j, t in pairs:
        if i == j:
            b[i] += a * t
        else:
            terms[tuple(sorted((i, j)))] += a * t
    need(all(type(t) is int for t in [*b, *terms.values()]), "integral program")
    return b, [(i, j, t) for (i, j), t in sorted(terms.items()) if t]


def normalized(data):
    if not data:
        return None
    linear, terms = data
    fields = [2 * l for l in linear]
    d = 0
    for i, j, t in terms:
        fields[i] += t
        fields[j] += t
        d = gcd(d, t)
    if any(fields):
        return None
    if not d:
        return []
    return [[i, j, (-t) // d] for i, j, t in terms]


def cubic(data):
    if not data:
        return {}
    b, terms = data
    nbr = [[] for _ in b]
    for i, j, t in terms:
        nbr[i].append(t)
        nbr[j].append(t)
    out = {}
    for i, w in enumerate(nbr):
        if len(w) == 3:
            values = [
                (-1) ** (3 - sum(a)) * max(0, b[i] + sum(v * t for v, t in zip(a, w)))
                for a in product((0, 1), repeat=3)
            ]
            out[str(i)] = sum(values)
    return out


def value(data, mask):
    b, t = data
    x = [(mask >> i) & 1 for i in range(len(b))]
    return sum(z * l for z, l in zip(x, b)) + sum(w * x[i] * x[j] for i, j, w in t)


def witness(data):
    """Use a single feasible maximizer of the small program. Any mask is valid."""
    from experiments.paper_evidence_v1.questions import bits, subsets

    b, terms = data
    factors = [(1 << i, {0: 0, 1 << i: l}) for i, l in enumerate(b)]
    for i, j, t in terms:
        u, v = 1 << i, 1 << j
        factors.append((u | v, {0: 0, u: 0, v: 0, u | v: t}))
    todo = (1 << len(b)) - 1
    back = []
    while todo:
        scopes = {q: q for q in bits(todo)}
        for mask, _ in factors:
            for q in bits(mask):
                scopes[q] |= mask
        q = min(scopes, key=lambda j: scopes[j].bit_count())
        boundary = scopes[q] ^ q
        if boundary.bit_count() > LIMIT:
            return 0
        part = [(m, table) for m, table in factors if m & q]
        factors = [(m, table) for m, table in factors if not m & q]
        best = {}
        choice = {}
        for x in subsets(boundary):
            zero = sum(table[x & m] for m, table in part)
            one = sum(table[(x | q) & m] for m, table in part)
            best[x] = max(zero, one)
            choice[x] = q if one > zero else 0
        back.append((boundary, choice))
        if boundary:
            factors.append((boundary, best))
        todo ^= q
    mask = 0
    for key, which in reversed(back):
        mask |= which[mask & key]
    return mask


def union(data, edges):
    b, t = data
    truth = {tuple(p) for p in edges}
    term = {(i, j): v for i, j, v in t}
    links = sorted(truth | set(term))
    graph = [[] for _ in b]
    for e, (i, j) in enumerate(links):
        v = term.get((i, j), 0)
        real = int((i, j) in truth)
        graph[i].append((j, e, v, real, 1))
        graph[j].append((i, e, v, real, -1))
    return links, graph


def local(b, nbr):
    """Keep each allowed central value, including both values of a tied bit."""
    for labels in product((0, 1), repeat=len(nbr)):
        change = b + sum(v * k[2] for v, k in zip(labels, nbr))
        for center in (0, 1):
            if (2 * center - 1) * change < 0:
                continue
            benefit = 0
            raw = b * center
            message = []
            for v, (_, e, q, real, sign) in zip(labels, nbr):
                # Assign each original and predicted edge to its lower-numbered endpoint.
                if sign == 1:
                    benefit += real * (center ^ v)
                    raw += q * center * v
                    code = 2 * center + v
                else:
                    code = 2 * v + center
                # The all-zero message on this edge is the reference gauge.
                if code:
                    message.append((3 * e + code, sign))
            yield benefit, raw, message


def evaluate(data, edges, mask, params):
    links, nbr = union(data, edges)
    b = data[0]
    need(0 <= mask < (1 << len(b)) and type(mask) is int, "assignment")
    need(
        len(params) == 1 + 3 * len(links)
        and all(type(w) is int for w in params)
        and params[0] >= 0,
        "multiplier",
    )
    total = -params[0] * value(data, mask)
    for u, lst in enumerate(nbr):
        need(len(lst) <= LIMIT, "degree")
        total += max(
            D * c + params[0] * f + sum(params[j] * s for j, s in msg)
            for c, f, msg in local(b[u], lst)
        )
    need(total >= 0, "inconsistent bound")
    return min(len(edges) * D, total)


def propose(data, edges):
    """Fit the free messages. Final validity uses integer arithmetic alone."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    import numpy as np

    if data is None:
        return dict(reason="no program", upper=D * len(edges))
    links, nbr = union(data, edges)
    if max(map(len, nbr)) > LIMIT:
        return dict(reason="degree limit", upper=D * len(edges))
    mask = witness(data)
    fixed = 1 + 3 * len(links)
    size = fixed + len(nbr)
    cost = np.zeros(size)
    cost[0] = -value(data, mask)
    cost[fixed:] = 1
    rows, cols, vals, right = [], [], [], []
    for i, ns in enumerate(nbr):
        for c, f, msg in local(data[0][i], ns):
            for j, t in [(0, f), (fixed + i, -1), *msg]:
                if t:
                    rows.append(len(right))
                    cols.append(j)
                    vals.append(t)
            right.append(-c)
    mat = coo_matrix((vals, (rows, cols)), shape=(len(right), size)).tocsr()
    fit = linprog(
        cost,
        A_ub=mat,
        b_ub=right,
        bounds=[(0, None)] + [(None, None)] * (size - 1),
        method="highs-ds",
    )
    if not fit.success:
        return dict(reason="message fit unavailable", upper=D * len(edges))
    params = [int(round(z * D)) for z in fit.x[:fixed]]
    params[0] = max(0, params[0])
    cap = evaluate(data, edges, mask, params)
    return dict(mask=mask, params=params, upper=cap, score=value(data, mask))


def independent(data, edges, certificate):
    """No LP. Recompute all local maxima, assigning the messages by ordered endpoints."""
    if "reason" in certificate:
        need(certificate["upper"] == len(edges) * D, "fallback")
        return certificate["upper"]
    b, terms = data
    n = len(b)
    weights = {(i, j): q for i, j, q in terms}
    goal = set(map(tuple, edges))
    m = certificate["mask"]
    p = certificate["params"]
    need(
        type(m) is int
        and 0 <= m < 1 << n
        and all(type(a) is int for a in p)
        and p[0] >= 0,
        "integer witness",
    )
    links = sorted(goal | set(weights))
    need(len(p) == 1 + 3 * len(links), "messages")
    select = {i for i in range(n) if m >> i & 1}
    base = sum(b[i] for i in select) + sum(
        t for i, j, t in terms if i in select and j in select
    )
    need(base == certificate["score"], "copied assignment")
    bound = -base * p[0]
    for i in range(n):
        incident = [(e, u, v) for e, (u, v) in enumerate(links) if i in (u, v)]
        best = None
        for a in range(1 << (len(incident) + 1)):
            bit = a & 1
            slope = b[i]
            total = bit * p[0] * b[i]
            for j, (e, u, v) in enumerate(incident, 1):
                other = (a >> j) & 1
                left, right = (bit, other) if i == u else (other, bit)
                q = weights.get((u, v), 0)
                slope += q * other
                msg = [0, *p[3 * e + 1 : 3 * e + 4]][2 * left + right]
                if i == u:
                    total += (
                        D * int((u, v) in goal) * (left ^ right)
                        + p[0] * q * left * right
                        + msg
                    )
                else:
                    total -= msg
            if (bit and slope >= 0) or (not bit and slope <= 0):
                best = max(best, total) if best is not None else total
        need(best is not None, "no stationary option")
        bound += best
    need(
        0 <= min(bound, D * len(edges)) == certificate["upper"], "integer verification"
    )
    return certificate["upper"]
