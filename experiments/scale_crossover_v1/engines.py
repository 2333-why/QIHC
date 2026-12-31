"""Compare the original schedules with and without the same recombination."""

import ctypes as C
from functools import lru_cache
import numpy as np

from qihc.experiment_runtime.storage import digest, load
from experiments.scale_cut_v1.engines import need, kernel, snapshot
from experiments.scale_topology_v1 import engines as original
from .build import LIB


CYCLIC = {"cyclic_heat_joined": 11, "cyclic_metro_joined": 12}
PLAIN = ("heat", "metro", "cyclic_heat", "cyclic_metro")
AUGMENTED = ("joined", "metro_joined", *CYCLIC)
ARMS = PLAIN + AUGMENTED


@lru_cache(None)
def library():
    need(load(LIB.parent / "built.json")["binary"] == digest(LIB), "library signature")
    dll = C.CDLL(str(LIB))
    dll.cyclic_join.argtypes = kernel().solve_cut.argtypes
    dll.fixed_length.argtypes = [*dll.cyclic_join.argtypes[:7], C.c_void_p]
    return dll


def checked(arm, row, e, warm, budgets, warm_ms):
    need(arm in ARMS, "unregistered control")
    return original.checked(
        "joined" if arm in CYCLIC else arm, row, e, warm, budgets, warm_ms
    )


def run(arm, e, warm, seed, budgets, warm_ms):
    need(arm in ARMS, "unknown control")
    if arm not in CYCLIC:
        return original.run(arm, e, warm, seed, budgets, warm_ms)
    z = len(budgets)
    spin = 2 * warm.astype(np.int32) - 1
    caps = np.array(budgets, np.float64)
    values = np.empty(4 * z, np.int32)
    times = np.empty(4 * z, np.float64)
    masks = np.empty((4 * z, len(warm)), np.uint8)
    info = np.zeros(7, np.float64)
    rc = library().cyclic_join(
        len(warm),
        len(e),
        e.ctypes.data,
        spin.ctypes.data,
        seed,
        CYCLIC[arm],
        z,
        caps.ctypes.data,
        warm_ms,
        values.ctypes.data,
        times.ctypes.data,
        masks.ctypes.data,
        info.ctypes.data,
    )
    need(rc == 0, f"cyclic observer status {rc}")
    row = dict(
        prep_ms=info[0],
        solve_ms=info[1],
        status="LIMIT",
        certified=False,
        **dict(
            zip(
                ("visits", "updates", "checkpoints", "merges", "joint_wins"),
                map(int, info[2:]),
                strict=True,
            )
        ),
    )
    for j, name in enumerate(("base", "base_total", "pool", "pool_total")):
        row[name] = [
            snapshot(values[k], times[k], masks[k]) for k in range(j * z, (j + 1) * z)
        ]
    for suffix, name in [("", "search"), ("_total", "total")]:
        row[name] = [
            max(x, y, key=lambda p: p["v"])
            for x, y in zip(row["base" + suffix], row["pool" + suffix], strict=True)
        ]
    return checked(arm, row, e, warm, budgets, warm_ms)
