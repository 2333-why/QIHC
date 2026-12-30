"""Read-only sweep observers. Both histories are timed, saved and checked."""

import ctypes as C
from functools import lru_cache
import numpy as np
from qihc.experiment_runtime.storage import digest, load
from experiments.scale_cut_v1.engines import kernel, need, snapshot, run as raw, check
from .build import LIB

POOL = dict(one=1, both=2, cycle=3, stream=4, polish=5, metro_stream=6, sa_stream=7)


@lru_cache(None)
def compiled():
    need(load(LIB.parent / "built.json")["binary"] == digest(LIB), "observer build")
    h = C.CDLL(str(LIB))
    h.pool_cut.argtypes = kernel().solve_cut.argtypes
    i, ptr = C.c_int, C.c_void_p
    h.try_pair.argtypes = [i, i, ptr, ptr, ptr, i, ptr]
    h.trajectory.argtypes = [i, i, ptr, ptr, C.c_uint, i, i, ptr]
    return h


def checked(out, e, warm, budgets, warm_ms):
    check(out, e, warm, budgets, warm_ms)
    need(out["solve_ms"] >= budgets[-1], "early return")
    if "base" in out:
        for category in ("base", "pool"):
            pair = dict(
                search=out[category],
                total=out[category + "_total"],
                prep_ms=out["prep_ms"],
            )
            check(pair, e, warm, budgets, warm_ms)
        for k in ("", "_total"):
            for b, p, x, s in zip(
                out["base" + k],
                out["pool" + k],
                out["search" if not k else "total"],
                out["sample" + k],
            ):
                need(
                    x == (b if b["v"] >= p["v"] else p) and b["v"] >= s["v"],
                    "nested histories",
                )
    return out


def run(a, e, warm, seed, budgets, warm_ms):
    if a not in POOL:
        return checked(
            raw(a, e, warm, seed, budgets, warm_ms), e, warm, budgets, warm_ms
        )
    n = len(warm)
    z = len(budgets)
    spin = 2 * warm.astype(np.int32) - 1
    cutoff = np.array(budgets, np.float64)
    values = np.empty(6 * z, np.int32)
    times = np.empty(6 * z, np.float64)
    masks = np.empty((6 * z, n), np.uint8)
    info = np.zeros(7, np.float64)
    ret = compiled().pool_cut(
        n,
        len(e),
        e.ctypes.data,
        spin.ctypes.data,
        seed,
        POOL[a],
        z,
        cutoff.ctypes.data,
        float(warm_ms),
        values.ctypes.data,
        times.ctypes.data,
        masks.ctypes.data,
        info.ctypes.data,
    )
    need(ret == 0, "conditional merge " + str(ret))
    out = dict(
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
    for j, name in enumerate(
        ("pool", "pool_total", "sample", "sample_total", "base", "base_total")
    ):
        out[name] = [
            snapshot(values[u], times[u], masks[u]) for u in range(j * z, (j + 1) * z)
        ]
    for k in ("", "_total"):
        out["search" if not k else "total"] = [
            b if b["v"] >= p["v"] else p
            for b, p in zip(out["base" + k], out["pool" + k])
        ]
    return checked(out, e, warm, budgets, warm_ms)
