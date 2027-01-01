"""Binary control variants using a shared, checked timing mechanism."""

from functools import lru_cache
import ctypes as ct
import numpy as np

from experiments.cut_profile_v1 import engine as baseline
from experiments.cut_profile_v1.engine import need
from . import build

METHODS = tuple(build.MODES)


@lru_cache(None)
def library():
    build.check()
    h = ct.CDLL(str(build.LIB))
    i, p = ct.c_int, ct.c_void_p
    h.profile_cut.argtypes = [i, i, p, i, i, ct.c_uint, ct.c_double, p, p]
    for method in ("verify_transition", "test_compact"):
        getattr(h, method).argtypes = [i, i, p, ct.c_uint, i]
    return h


def check(row, n, e, method, ms):
    need(row["arm"] == method and method in METHODS, "transition label")
    family = "heat3" if build.MODES[method][1] else "cyclic3"
    baseline.check(dict(row, arm=family), n, e, family, ms)
    s = row["stats"]
    v = s["core_vertices"]
    need(s["visits"] % (8 * v) == 0 if v else s["visits"] == 0, "complete sweeps")
    return row


def run(n, e, seed, method, ms):
    baseline.verify_edges(n, e)
    need(0 < seed < 2**31 and 0 < ms <= 60000 and method in METHODS, "input")
    out = np.empty(n, np.uint8)
    raw = np.zeros(24, np.float64)
    rv = library().profile_cut(
        n,
        len(e),
        e.ctypes.data,
        3,
        build.MODES[method][0],
        seed,
        ms,
        out.ctypes.data,
        raw.ctypes.data,
    )
    need(rv == 0, "solver")
    stats = {
        k: (float(x) if k.endswith("_ms") or k == "guard" else int(x))
        for k, x in zip(baseline.STATS, raw)
    }
    row = dict(arm=method, budget=ms, seed=seed, answer=baseline.blob(out), stats=stats)
    return check(row, n, e, method, ms)
