"""Return the fully expanded vector under the original deadline convention."""

import ctypes as C
from functools import lru_cache
import numpy as np

from experiments.cut_profile_v1 import engine as old
from experiments.cut_profile_v1.engine import need
from . import build

CODES = {"heat_time": 25, "cyclic_time": 32, "heat_compact": 65, "cyclic_compact": 72}


@lru_cache(None)
def library():
    build.check()
    lib = C.CDLL(str(build.LIB))
    i, p = C.c_int, C.c_void_p
    lib.test_compact.argtypes = [i, i, p, C.c_uint, i]
    lib.profile_cut.argtypes = [i, i, p, i, i, C.c_uint, C.c_double, p, p]
    return lib


def check(row, n, e, method, ms):
    need(row["arm"] == method and method in CODES, "compact arm")
    family = "cyclic3" if method.startswith("cyclic") else "heat3"
    old.check(dict(row, arm=family), n, e, family, ms)
    s = row["stats"]
    v = s["core_vertices"]
    need(
        (not v and not s["visits"]) or (v and s["visits"] % (8 * v) == 0),
        "complete sweeps",
    )
    return row


def run(n, e, seed, method, ms):
    old.verify_edges(n, e)
    need(method in CODES and 1 <= seed < 2**31 and 0 < ms <= 60000, "timing")
    out = np.empty(n, np.uint8)
    raw = np.zeros(24, np.float64)
    code = library().profile_cut(
        n,
        len(e),
        e.ctypes.data,
        3,
        CODES[method],
        seed,
        ms,
        out.ctypes.data,
        raw.ctypes.data,
    )
    need(code == 0, "compact kernel failure")
    data = {
        k: (float(x) if k.endswith("_ms") or k == "guard" else int(x))
        for k, x in zip(old.STATS, raw)
    }
    return check(
        dict(arm=method, budget=ms, seed=seed, answer=old.blob(out), stats=data),
        n,
        e,
        method,
        ms,
    )
