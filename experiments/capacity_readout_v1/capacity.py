"""Classical half-list combination applied to sampled decisions of a single capacity row."""

import time
import numpy as np
from experiments.blind_transfer_v1.common import require
from experiments.conditional_search_v1.block import factors
from experiments.program_control_v1.policy import after
from experiments.local_probes_v1 import control
from experiments.decision_audit_v1.policies import schedule
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.factor_search import objective_scale
from qihc.generic.bounded import violations, objective

METHODS = ("baseline", "proposals", "visited", "uniform", "one", "greedy")


def applies(m):
    if not m or m["logic"] or len(m["constraints"]) != 1 or len(m["variables"]) < 8:
        return False
    r = m["constraints"][0]
    obj = m["objective"]
    return (
        r["op"] == "le"
        and r["rhs"] >= 0
        and min(r["a"]) > 0
        and obj["sense"] == "max"
        and not obj["quadratic"]
        and min(obj["linear"]) >= 0
        and all(v["lower"] == 0 and v["upper"] == 1 for v in m["variables"])
    )


def coeff(m):
    r = m["constraints"][0]
    return (
        np.asarray(r["a"], dtype=np.int64),
        np.asarray(m["objective"]["linear"], dtype=np.int64),
        r["rhs"],
    )


def paths(m, cid, s):
    """Observe every evaluated point and every retained point of the original dense prefix."""
    n = len(m["variables"])
    rng = np.random.default_rng(seed(cid, s, "search"))
    x = rng.integers(0, 2, (16, n))
    scale = objective_scale(m)
    low = min(0.02, 1 / (4 * scale))

    def score(z):
        r = violations(m, z)
        f = -objective(m, z) / scale
        return r.sum(1), f, f + 3 * (r * r).sum(1)

    v, f, e = score(x)
    proposals = np.empty((1792, n), np.int8)
    visits = np.empty_like(proposals)
    visits[:16] = proposals[:16] = x
    best = None
    for used in range(16, 1793, 16):
        i = int(np.lexsort((np.arange(16), f, v))[0])
        if best is None or (v[i], f[i]) < best:
            best = (v[i], f[i])
            point = x[i].tolist()
        if used == 1792:
            break
        col = int(rng.integers(n))
        y = x.copy()
        y[:, col] ^= 1
        nv, nf, ne = score(y)
        temp = low ** (used / 2048)
        hit = rng.random(16) < 1 / (1 + np.exp(np.clip((ne - e) / temp, -700, 700)))
        x[hit], v[hit], f[hit], e[hit] = y[hit], nv[hit], nf[hit], ne[hit]
        proposals[used : used + 16] = y
        visits[used : used + 16] = x
    return point, proposals, visits


def wide_finish(m, cid, s, start):
    """Use bytes for n > 32. Same four probes, then 186 unseen neighbors in six batches."""
    plan = control.trial(m, start, cid, s)
    x = np.asarray(plan["start"], dtype=np.int8)
    seen = {x.tobytes()}
    n = len(x)
    require(n in (50, 100), "external sizes")
    for t, j in enumerate(schedule(plan["rule"]), 1):
        rng = np.random.default_rng(seed(cid, s, "probe141", j, t))
        block = [x]
        yes, no = np.flatnonzero(x), np.flatnonzero(1 - x)
        for draw in range(2000):
            y = x.copy()
            if j == 1 and len(yes) and len(no) and draw < 500:
                y[int(rng.choice(yes))] = 0
                y[int(rng.choice(no))] = 1
            else:
                r = (1 if len(block) % 2 == 1 else 2, 2, 3, 0)[j]
                if j == 3:
                    r = int(rng.integers(2, 6))
                if draw >= 500:
                    r = 2
                y[rng.choice(n, r, replace=False)] ^= 1
            h = y.tobytes()
            if h not in seen:
                seen.add(h)
                block.append(y)
            if len(block) == 32:
                break
        require(len(block) == 32, "neighbors")
        a = np.asarray(block)
        i = np.lexsort((np.arange(32), -objective(m, a), violations(m, a).sum(1)))[0]
        x = a[i]
    require(len(seen) == 187, "repair budget")
    return x.tolist()


def splits(n, cid, s):
    r = np.random.default_rng(seed(cid, s, "capacity-halves"))
    return [r.permutation(n)[: n // 2] for _ in range(8)]


def join(x, w, p, cap, left, total_w, total_p):
    """For each left half, retain the most valuable right half that fits."""
    a = x[:, left]
    lw, lp = a @ w[left], a @ p[left]
    rw, rp = total_w - lw, total_p - lp
    order = np.argsort(rw, kind="stable")
    profits = rp[order]
    prefix = np.maximum.accumulate(profits)
    changes = np.r_[True, prefix[1:] > prefix[:-1]]
    params = np.maximum.accumulate(np.where(changes, np.arange(len(x)), 0))
    offset = np.searchsorted(rw[order], cap - lw, side="right") - 1
    scores = np.where(offset < 0, -1, lp + prefix[offset])
    k = int(scores.argmax())
    if scores[k] < 0:
        return -1, None
    right = order[params[offset[k]]]
    z = x[right].copy()
    z[left] = x[k, left]
    require(z @ w <= cap and z @ p == scores[k], "join mismatch")
    return int(scores[k]), z


def combined(pool, start, w, p, cap, masks):
    x = np.vstack((np.asarray(start, dtype=np.int8), pool))
    tw, tp = x @ w, x @ p
    best = int(tp[0]) if tw[0] <= cap else -1
    result = x[0]
    for k, mask in enumerate(masks):
        val, y = join(x, w, p, cap, mask, tw, tp)
        if val > best:
            result, best = y, val
        if k == 0:
            first = result.tolist()
    return result.tolist(), first


def ratio(w, p, cap):
    x = np.zeros(len(p), dtype=np.int8)
    for j in sorted(range(len(p)), key=lambda i: -p[i] / w[i] if w[i] else -np.inf):
        if w[j] <= cap and p[j] > 0:
            cap -= int(w[j])
            x[j] = 1
    return x.tolist()


def solve(m, cid, s, expected=None, external=False):
    eligible = applies(m)
    if not external and not eligible:
        return dict(selected=False, solutions=dict.fromkeys(METHODS, expected), time={})
    w, p, cap = coeff(m)
    begin = time.perf_counter()
    start, proposals, visits = paths(m, cid, s)
    base = (
        wide_finish(m, cid, s, start)
        if external
        else after(m, factors(m), cid, s, start, False)["program"]
    )
    costs = dict(baseline=time.perf_counter() - begin)
    if not external:
        require(base == expected, "171 decision mismatch " + cid)
    answers = dict.fromkeys(METHODS, base)
    before = time.perf_counter()
    answers["greedy"] = ratio(w, p, cap)
    costs["greedy"] = time.perf_counter() - before
    if eligible:
        before = time.perf_counter()
        masks = splits(len(w), cid, s)
        costs["masks"] = time.perf_counter() - before
        for label, pool in (
            ("proposals", proposals),
            ("visited", visits),
            ("uniform", None),
        ):
            before = time.perf_counter()
            if pool is None:
                rng = np.random.default_rng(seed(cid, s, "capacity-uniform"))
                pool = rng.integers(0, 2, (1792, len(w)), dtype=np.int8)
                costs["draw_uniform"] = time.perf_counter() - before
                before = time.perf_counter()
            best, one = combined(pool, base, w, p, cap, masks)
            costs[label] = time.perf_counter() - before
            answers[label] = best
            if label == "proposals":
                answers["one"] = one
    return dict(selected=eligible, solutions=answers, time=costs)
