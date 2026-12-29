"""Passive observation of original solver calls, isolated to a single worker process."""

from contextlib import ExitStack
from unittest.mock import patch
import numpy as np

from experiments.conditional_archive_v1 import readout
from experiments.conditional_search_v1 import block
from experiments.contract_feedback_v1 import moves
from experiments.feedback_blocks_v1 import kernel
from experiments.local_probes_v1 import control
from experiments.program_control_v1.policy import after
from experiments.sampler_transfer_v1 import search
from experiments.contract_feedback_v1.archive import require
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import objective, violations

BUDGET = 2048
OBSERVED = (readout, block, moves, kernel, control, search)


def encode(x):
    x = np.asarray(x)
    require(
        x.ndim == 2 and 0 < x.shape[1] <= 31 and np.all((x == 0) | (x == 1)),
        "expected binary states",
    )
    return (
        x.astype(np.uint32) @ (np.uint32(1) << np.arange(x.shape[1], dtype=np.uint32))
    ).astype(np.uint32)


def decode(codes, n):
    require(0 < n <= 31 and np.all(codes < 2**n), "integer encoding")
    return ((codes[:, None] >> np.arange(n)) & 1).astype(int)


def trace(m, cid, s, guided, expected):
    """Count every charged residual call. Include unscored parallel states for free."""
    n = len(m["variables"])
    require(
        8 <= n <= 31
        and not m["logic"]
        and all((v["lower"], v["upper"]) == (0, 1) for v in m["variables"]),
        "unsupported domain",
    )
    fac = block.factors(m)
    parallel = guided and not np.all(fac[1] | np.eye(n, dtype=bool))
    rows = []
    counts = [0, 0]

    def record(z, free):
        rows.append(z.copy())
        counts[int(free)] += len(z)

    def watch(spec, z):
        require(spec is m, "mixed score stream")
        record(z, False)
        return violations(spec, z)

    original = readout.corners

    def corners(spec, f, x, free, scale):
        # x is the pre-update state. Initialization is already charged.
        if counts[0] > 16:
            record(x, True)
        return original(spec, f, x, free, scale)

    with ExitStack() as scope:
        for mod in OBSERVED:
            require(mod.violations is violations, "nested observer")
            scope.enter_context(patch.object(mod, "violations", watch))
        scope.enter_context(patch.object(readout, "corners", corners))
        if parallel:
            x, last = readout.prefix(m, fac, cid, s)
            record(last, True)
        else:
            x = kernel.heat(m, fac, cid, s, False, True)
        require(counts[0] == 1792, "prefix charge")
        if guided:
            end = after(m, fac, cid, s, x, False)["program"]
        else:
            end, spent = search.polish(
                m, x, np.random.default_rng(seed(cid, s, "polish"))
            )
            require(spent == 256, "reserve")
    require(end == expected, "endpoint mismatch " + str((cid, s, guided)))
    require(counts == [BUDGET, 37 * 16 if parallel else 0], "budget or missing samples")
    codes = encode(np.vstack(rows))
    require(encode([end])[0] in codes, "returned state absent")
    return codes


def rank(m, pool, returned):
    """An offline reranker. Retain the online decision on rank ties."""
    require(np.any(np.all(pool == returned, axis=1)), "incumbent absent")
    z = np.vstack([returned, pool])
    v = violations(m, z).sum(1)
    f = objective(m, z) * (1 if m["objective"]["sense"] == "min" else -1)
    return int(encode(z[[np.lexsort((np.arange(len(z)), f, v))[0]]])[0])


def outcomes(ref, codes, choices):
    """Truth is used only on a sealed trajectory. Compute the oracle and auditable endpoints."""
    m = ref["gold"]
    pool = decode(codes, len(m["variables"]))
    feasible = violations(m, pool).sum(1) == 0
    hit = feasible & (np.abs(objective(m, pool) - ref["optimum"]) < 1e-6)
    out = dict(
        oracle=int(hit.any()),
        feasible=int(feasible.any()),
        unique=int(len(np.unique(codes))),
        size=len(codes),
    )
    for k, x in choices.items():
        ids = np.flatnonzero(codes == x)
        require(len(ids) > 0, "choice outside archive")
        out[k] = int(hit[ids[0]])
        out[k + "_feasible"] = int(feasible[ids[0]])
    return out
