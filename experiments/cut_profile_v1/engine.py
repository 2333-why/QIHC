"""One timed arm returns one fully expanded cut, with independent objective checks."""

import ctypes as C
from functools import lru_cache

import numpy as np
from experiments.scale_cut_v1.engines import (
    need,
    verify_edges,
    objective,
    restore,
    blob,
)
from . import build

STATS = (
    "warm",
    "warm_ms",
    "eliminated_ms",
    "core_vertices",
    "core_edges",
    "offset",
    "scale",
    "n0",
    "n1",
    "n2",
    "n3",
    "odd_created",
    "guard",
    "decoded_warm",
    "ready_ms",
    "visits",
    "search_stop_ms",
    "late",
    "elapsed_ms",
    "last_ms",
    "value",
)
CODES = {"heat": 5, "cyclic": 12}
ARMS = tuple(f"{k}{d}" for d in (0, 2, 3) for k in CODES)


@lru_cache(None)
def library():
    build.check()
    h = C.CDLL(str(build.LIB))
    p, i = C.c_void_p, C.c_int
    h.audit_profile.argtypes = [i, i, p, i, p, p, p, p, p]
    h.profile_cut.argtypes = [i, i, p, i, i, C.c_uint, C.c_double, p, p]
    return h


def profile(n, e, d, x):
    verify_edges(n, e)
    z = 2 * np.array(x, dtype=np.int32) - 1
    need(z.shape == (n,) and np.all(abs(z) == 1) and d in (0, 1, 2, 3), "profile input")
    sol = np.empty(n, np.int32)
    indices = np.empty(n, np.int32)
    links = np.empty_like(e)
    meta = np.zeros(10, np.int32)
    ret = library().audit_profile(
        n,
        len(e),
        e.ctypes.data,
        d,
        z.ctypes.data,
        sol.ctypes.data,
        indices.ctypes.data,
        links.ctypes.data,
        meta.ctypes.data,
    )
    need(ret == 0, "profile error")
    k, m, b, unit, val, odd = map(int, meta[:6])
    keep, edges = indices[:k], links[:m]
    y = (sol > 0).astype(np.uint8)
    key = (z[keep] > 0).astype(np.uint8)
    need(
        len(set(keep)) == k and k + meta[6:].sum() == n and np.all(y[keep] == key),
        "retained",
    )
    if m:
        verify_edges(k, edges)
        need(np.all(np.bincount(edges[:, :2].ravel(), minlength=k) > d), "irreducible")
    need(
        2 * val == b + unit * objective(key, edges) and val == objective(y, e),
        "reconstruction",
    )
    return y, keep, edges, meta


def check(result, n, e, arm, ms):
    kernel, depth = arm[:-1], int(arm[-1])
    need(arm in ARMS and result["arm"] == arm and result["budget"] == ms, "arm")
    s = result["stats"]
    need(
        all(np.isfinite(v) and (v >= 0 or k == "offset") for k, v in s.items()),
        "bounds",
    )
    need(
        s["warm_ms"] <= s["eliminated_ms"] <= s["ready_ms"] <= s["elapsed_ms"], "clock"
    )
    need(s["last_ms"] <= ms and s["last_ms"] <= s["elapsed_ms"], "late answer")
    need(
        s["core_vertices"] + sum(s[f"n{i}"] for i in range(4)) == n
        and s["core_edges"] <= len(e)
        and s["scale"] in (1, 2),
        "sizes",
    )
    if depth == 0:
        need((s["core_vertices"], s["core_edges"]) == (n, len(e)), "baseline")
    if depth < 3:
        need(s["n3"] == s["odd_created"] == 0, "unexpected triangle")
    if s["warm_ms"] <= ms:
        need(s["decoded_warm"] >= s["warm"], "start regression")
    if s["visits"]:
        need(s["ready_ms"] <= s["search_stop_ms"] <= s["elapsed_ms"], "search timer")
    decision = restore(result["answer"], n)
    need(
        s["value"] >= s["decoded_warm"] and s["value"] == objective(decision, e),
        "score",
    )
    need(s["last_ms"] > 0 or not decision.any(), "fallback")
    return result


def run(n, e, seed, arm, ms):
    verify_edges(n, e)
    need(arm in ARMS and 0 < seed < 2**31 and 0 < ms <= 60000, "timing arguments")
    answers = np.empty(n, np.uint8)
    stats = np.zeros(24, np.float64)
    ret = library().profile_cut(
        n,
        len(e),
        e.ctypes.data,
        int(arm[-1]),
        CODES[arm[:-1]],
        seed,
        ms,
        answers.ctypes.data,
        stats.ctypes.data,
    )
    need(ret == 0, "profiling kernel returned " + str(ret))
    data = {
        key: (float(v) if key.endswith("_ms") or key == "guard" else int(v))
        for key, v in zip(STATS, stats)
    }
    return check(
        dict(arm=arm, budget=ms, seed=seed, stats=data, answer=blob(answers)),
        n,
        e,
        arm,
        ms,
    )
