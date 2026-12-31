"""Nine baselines and five equal-frequency observers."""

import ctypes as C
from functools import lru_cache
import numpy as np
from qihc.experiment_runtime.storage import digest, load
from experiments.scale_cut_v1.engines import snapshot, kernel, need, check
from experiments.scale_matched_v1 import engines as site
from .build import LIB

OBS = dict(fixed_side=1, joined=2, metro_joined=3, sa_joined=4, greedy=5)
ARMS = (*site.ARMS, *OBS)


@lru_cache(None)
def compiled():
    need(load(LIB.parent / "built.json")["binary"] == digest(LIB), "observer library")
    h = C.CDLL(str(LIB))
    h.paired_cut.argtypes = kernel().solve_cut.argtypes
    h.audit_chain.argtypes = [*h.paired_cut.argtypes[:7], C.c_void_p]
    h.trajectory.argtypes = h.audit_chain.argtypes
    return h


def checked(a, r, e, warm, budgets, warm_ms):
    if a not in OBS:
        return site.checked(r, e, warm, budgets, warm_ms, a in site.BLOCK)
    check(r, e, warm, budgets, warm_ms)
    need(not r["certified"] and r["solve_ms"] >= budgets[-1], "coverage")
    need(
        0 <= r["joint_wins"] <= r["merges"] and r["checkpoints"] <= r["merges"],
        "archive counts",
    )
    for kind in ("base", "pool"):
        check(
            dict(search=r[kind], total=r[kind + "_total"], prep_ms=r["prep_ms"]),
            e,
            warm,
            budgets,
            warm_ms,
        )
    for suffix, key in [("", "search"), ("_total", "total")]:
        for x, b, p in zip(r[key], r["base" + suffix], r["pool" + suffix], strict=True):
            need(x == (b if b["v"] >= p["v"] else p), "best eligible record")
    return r


def run(a, e, warm, seed, budgets, warm_ms):
    if a not in OBS:
        return site.run(a, e, warm, seed, budgets, warm_ms)
    n = len(warm)
    z = len(budgets)
    spin = 2 * warm.astype(np.int32) - 1
    caps = np.array(budgets, np.float64)
    values = np.empty(4 * z, np.int32)
    times = np.empty(4 * z, np.float64)
    masks = np.empty((4 * z, n), np.uint8)
    info = np.zeros(7, np.float64)
    ret = compiled().paired_cut(
        n,
        len(e),
        e.ctypes.data,
        spin.ctypes.data,
        seed,
        OBS[a],
        z,
        caps.ctypes.data,
        float(warm_ms),
        values.ctypes.data,
        times.ctypes.data,
        masks.ctypes.data,
        info.ctypes.data,
    )
    need(ret == 0, "record conflict " + str(ret))
    r = dict(
        prep_ms=info[0],
        solve_ms=info[1],
        visits=int(info[2]),
        updates=int(info[3]),
        checkpoints=int(info[4]),
        merges=int(info[5]),
        joint_wins=int(info[6]),
        status="LIMIT",
        certified=False,
    )
    for i, f in enumerate(("base", "base_total", "pool", "pool_total")):
        r[f] = [
            snapshot(values[j], times[j], masks[j]) for j in range(i * z, (i + 1) * z)
        ]
    for suffix, key in [("", "search"), ("_total", "total")]:
        r[key] = [
            b if b["v"] >= p["v"] else p
            for b, p in zip(r["base" + suffix], r["pool" + suffix], strict=True)
        ]
    return checked(a, r, e, warm, budgets, warm_ms)
