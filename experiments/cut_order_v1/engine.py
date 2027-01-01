"""Run the compact native ABI with the existing output validator."""

import ctypes as ct
from functools import lru_cache

import numpy as np

from experiments.cut_neutral_v1 import engine as prior
from experiments.cut_neutral_v1.engine import baseline, need
from . import build

METHODS = tuple(build.MODES)


@lru_cache(None)
def lib():
    build.check()
    lib = ct.CDLL(str(build.LIB))
    i, p = ct.c_int, ct.c_void_p
    lib.profile_cut.argtypes = [i, i, p, i, i, ct.c_uint, ct.c_double, p, p]
    lib.compare_paths.argtypes = [i, i, p, ct.c_uint, i]
    return lib


def check(row, n, e, method, ms):
    need(method in METHODS and row["arm"] == method, "order")
    _, block, law = build.MODES[method]
    match = next(k for k, v in prior.build.MODES.items() if v[1:] == (block, law))
    prior.check(dict(row, arm=match), n, e, match, ms)
    return row


def run(n, e, seed, method, ms):
    baseline.verify_edges(n, e)
    need(method in METHODS and 0 < seed < 2**31 and 0 < ms <= 60000, "input")
    x = np.empty(n, np.uint8)
    raw = np.zeros(24, np.float64)
    need(
        lib().profile_cut(
            n,
            len(e),
            e.ctypes.data,
            3,
            build.MODES[method][0],
            seed,
            ms,
            x.ctypes.data,
            raw.ctypes.data,
        )
        == 0,
        "native solve",
    )
    stats = {
        k: (float(v) if k.endswith("_ms") or k == "guard" else int(v))
        for k, v in zip(baseline.STATS, raw)
    }
    row = dict(arm=method, budget=ms, seed=seed, answer=baseline.blob(x), stats=stats)
    return check(row, n, e, method, ms)
