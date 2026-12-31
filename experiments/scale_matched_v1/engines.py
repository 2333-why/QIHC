"""Timed readout with the one-core budget charged to every candidate."""

import ctypes as C
from functools import lru_cache
import numpy as np

from qihc.experiment_runtime.storage import digest, load
from experiments.scale_cut_v1.engines import (
    kernel,
    need,
    snapshot,
    run as reference,
    check,
)
from .build import LIB

BLOCK = ("heat", "metro")
SINGLE = dict(site_heat=9, site_metro=10, cyclic_heat=11, cyclic_metro=12)
SPECIAL = ("sa", "tabu", "burer")
METHODS = dict(sa=3, tabu=4, heat=5, metro=6, **SINGLE)
ARMS = (*BLOCK, *SPECIAL, *SINGLE)


@lru_cache(None)
def compiled():
    need(load(LIB.parent / "built.json")["binary"] == digest(LIB), "matched build")
    h = C.CDLL(str(LIB))
    h.matched_cut.argtypes = kernel().solve_cut.argtypes
    h.test_sites.argtypes = kernel().solve_cut.argtypes[:7]
    h.test_intervals.argtypes = []
    return h


def checked(out, e, warm, budgets, warm_ms, is_block):
    check(out, e, warm, budgets, warm_ms)
    need(out["solve_ms"] >= budgets[-1] and not out["certified"], "coverage")
    for field, ref in [("sample", "search"), ("sample_total", "total")]:
        need((field in out) == is_block, "expected paired sample")
        if is_block:
            need(
                all(x["v"] >= y["v"] for x, y in zip(out[ref], out[field])),
                "completion bound",
            )
    return out


def run(a, e, warm, seed, budgets, warm_ms):
    if a == "burer":
        return checked(
            reference(a, e, warm, seed, budgets, warm_ms),
            e,
            warm,
            budgets,
            warm_ms,
            False,
        )
    n = len(warm)
    z = len(budgets)
    spin = 2 * warm.astype(np.int32) - 1
    cutoff = np.array(budgets, np.float64)
    values = np.empty(4 * z, np.int32)
    times = np.empty(4 * z, np.float64)
    masks = np.empty((4 * z, n), np.uint8)
    info = np.zeros(4, np.float64)
    ret = compiled().matched_cut(
        n,
        len(e),
        e.ctypes.data,
        spin.ctypes.data,
        seed,
        METHODS[a],
        z,
        cutoff.ctypes.data,
        float(warm_ms),
        values.ctypes.data,
        times.ctypes.data,
        masks.ctypes.data,
        info.ctypes.data,
    )
    need(ret == 0, "matched kernel " + str(ret))
    out = dict(
        prep_ms=info[0],
        solve_ms=info[1],
        visits=int(info[2]),
        updates=int(info[3]),
        status="LIMIT",
        certified=False,
    )
    fields = ["search", "total"]
    if a in BLOCK:
        fields += ["sample", "sample_total"]
    for j, name in enumerate(fields):
        out[name] = [
            snapshot(values[u], times[u], masks[u]) for u in range(j * z, (j + 1) * z)
        ]
    return checked(out, e, warm, budgets, warm_ms, a in BLOCK)
