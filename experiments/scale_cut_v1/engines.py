"""One supplied signed cut. Only an optimizer's own objective enters its record."""

from __future__ import annotations
import ctypes as C
from functools import lru_cache
import time
import numpy as np

from .build import LIB, digest
from qihc.experiment_runtime.storage import load

NATIVE = dict(burer=1, duarte=2, sa=3, tabu=4, heat=5, metro=6, heat64=7, restart=8)
SCALE = 1000.0


def now(t):
    return (time.perf_counter() - t) * SCALE


def need(v, label):
    if not v:
        raise ValueError(label)


def verify_edges(n, e):
    need(
        e.dtype == np.int32
        and e.flags.c_contiguous
        and e.shape[1:] == (3,)
        and len(e) > 0,
        "shape",
    )
    i, j, w = e.T
    need(
        0 < n < 2**25 and (0 <= i).all() and (i < j).all() and (j < n).all(), "vertices"
    )
    need(len(np.unique(i.astype("int64") * n + j)) == len(e), "duplicate edge")
    need(
        np.all(w != 0)
        and np.max(abs(w.astype("int64"))) <= 4096
        and np.sum(np.abs(w.astype("int64"))) < 2**29,
        "weight scale",
    )


def objective(x, e):
    i, j, w = e.T
    return int(np.dot((x[i] != x[j]).astype(np.int64), w.astype(np.int64)))


def blob(x):
    return np.packbits(x, bitorder="little").tobytes().hex()


def restore(s, n):
    v = np.unpackbits(
        np.frombuffer(bytes.fromhex(s), dtype=np.uint8), bitorder="little"
    )
    need(len(v) == ((n + 7) // 8) * 8 and not np.any(v[n:]), "mask length")
    return v[:n]


@lru_cache(None)
def kernel():
    need(load(LIB.parent / "built.json")["binary"] == digest(LIB), "native library")
    h = C.CDLL(str(LIB))
    i = C.c_int
    ptr = C.c_void_p
    h.warm_cut.argtypes = [i, i, ptr, C.c_uint, ptr]
    h.solve_cut.argtypes = [
        i,
        i,
        ptr,
        ptr,
        C.c_uint,
        i,
        i,
        ptr,
        C.c_double,
        ptr,
        ptr,
        ptr,
        ptr,
    ]
    return h


def common(n, e, seed):
    verify_edges(n, e)
    h = kernel()
    spins = np.empty(n, dtype=np.int32)
    t = time.perf_counter()
    v = h.warm_cut(n, len(e), e.ctypes.data, seed, spins.ctypes.data)
    x = (spins > 0).astype(np.uint8)
    used = now(t)
    need(v == objective(x, e) and x[0] == 0, "common start")
    return x, used


def snapshot(v, ms, x):
    return dict(v=int(v), ms=float(ms), x=blob(x))


def native(method, e, warm, seed, budgets, warm_ms):
    h = kernel()
    n = len(warm)
    z = len(budgets)
    arr = 2 * warm.astype(np.int32) - 1
    times = np.array(budgets, dtype=np.float64)
    vals = np.zeros(4 * z, dtype=np.int32)
    clock = np.zeros(4 * z, dtype=np.float64)
    xs = np.zeros((4 * z, n), dtype=np.uint8)
    info = np.zeros(4, dtype=np.float64)
    code = NATIVE[method]
    err = h.solve_cut(
        n,
        len(e),
        e.ctypes.data,
        arr.ctypes.data,
        seed,
        code,
        z,
        times.ctypes.data,
        float(warm_ms),
        vals.ctypes.data,
        clock.ctypes.data,
        xs.ctypes.data,
        info.ctypes.data,
    )
    need(err == 0, "C++ record mismatch " + str(err))
    out = dict(
        prep_ms=info[0],
        solve_ms=info[1],
        visits=int(info[2]),
        updates=int(info[3]),
        certified=False,
        status="LIMIT",
    )
    for j, k in enumerate(
        ("search", "total", "sample", "sample_total")
        if code >= 5
        else ("search", "total")
    ):
        out[k] = [snapshot(vals[t], clock[t], xs[t]) for t in range(j * z, (j + 1) * z)]
    return out


class Trace:
    def __init__(self, warm, e):
        self.clock = None
        self.n = len(warm)
        self.history = [(0.0, objective(warm, e), warm)]
        self.reports = 0

    def record(self, when, v, assign):
        self.reports += 1
        if v > self.history[-1][1]:
            x = np.asarray(assign(), dtype=np.uint8)
            self.history.append((when, v, x))

    def finish(self, prep, elapsed, budgets, warm_ms, **kw):
        out = dict(
            prep_ms=prep,
            solve_ms=elapsed,
            updates=len(self.history) - 1,
            reports=self.reports,
            **kw,
        )
        for k, offset in [("search", 0), ("total", warm_ms + prep)]:
            out[k] = [
                snapshot(
                    *next(
                        (
                            (v, t, x)
                            for t, v, x in reversed(self.history)
                            if t == 0 or t <= cap - offset
                        )
                    )
                )
                for cap in budgets
            ]
        return out


def cp(method, e, warm, seed, budgets, warm_ms):
    from ortools.sat.python import cp_model as sat

    n = len(warm)
    trace = Trace(warm, e)
    t = time.perf_counter()
    model = sat.CpModel()
    x = [model.new_bool_var("") for _ in range(n)]
    model.add(x[0] == 0)
    for a, b in zip(x, warm):
        model.add_hint(a, int(b))
    terms = []
    for u, v, w in e.tolist():
        hit = model.new_bool_var("")
        a, b = x[u], x[v]
        if w < 0:
            b = ~b
        # A rewarded positive literal requires a satisfied signed edge.
        model.add_bool_or([~hit, a, b])
        model.add_bool_or([~hit, ~a, ~b])
        model.add_hint(hit, int((warm[u] != warm[v]) == (w > 0)))
        terms.append(abs(w) * hit)
    adjust = int(np.minimum(0, e[:, 2]).sum())
    model.maximize(sat.LinearExpr.sum(terms) + adjust)
    solver = sat.CpSolver()
    par = solver.parameters
    par.num_workers = 1
    par.random_seed = int(seed) & 0x7FFFFFFF
    par.max_time_in_seconds = budgets[-1] / 1000.0
    if method == "cp_fast":
        par.cp_model_presolve = False
        par.linearization_level = 0
    elif method == "cp_lp":
        par.linearization_level = 2
    else:
        need(method == "cp", "cp arm")

    class Hook(sat.CpSolverSolutionCallback):
        def on_solution_callback(self):
            elapsed = now(trace.clock)
            raw = self.response_proto.solution
            vals = np.fromiter((raw[i] for i in range(n)), count=n, dtype=np.uint8)
            # An implication may leave an earned edge unclaimed. Always score x itself.
            v = objective(vals, e)
            need(v >= round(self.objective_value), "reification")
            trace.record(now(trace.clock), v, lambda: vals)

    cb = Hook()
    trace.clock = time.perf_counter()
    status = solver.solve(model, cb)
    elapsed = now(trace.clock)
    valid = status in (sat.FEASIBLE, sat.OPTIMAL)
    need(valid or status == sat.UNKNOWN, "cp status")
    if valid:
        vals = np.array(solver.response_proto.solution, dtype=np.uint8)[:n]
        valid_v = objective(vals, e)
        trace.record(now(trace.clock), valid_v, lambda: vals)
    proved = status == sat.OPTIMAL
    if proved:
        need(round(solver.objective_value) == trace.history[-1][1], "proof")
    return trace.finish(
        (trace.clock - t) * 1000,
        elapsed,
        budgets,
        warm_ms,
        status=solver.status_name(status),
        certified=proved and elapsed <= budgets[-1],
        ub=float(solver.best_objective_bound) if valid else None,
    )


def scip(method, e, warm, seed, budgets, warm_ms, monitor=None):
    from pyscipopt import Model, Eventhdlr, SCIP_EVENTTYPE

    trace = Trace(warm, e)
    n = len(warm)
    t = time.perf_counter()
    model = Model()
    model.hideOutput()
    model.setIntParam("parallel/maxnthreads", 1)
    model.setIntParam("lp/threads", 1)
    model.setIntParam("randomization/randomseedshift", int(seed) % 2147483647)
    model.setIntParam("timing/clocktype", 2)
    model.setRealParam("limits/time", budgets[-1] / 1000.0)
    x = [model.addVar(vtype="B") for i in range(n)]
    model.chgVarUb(x[0], 0)
    model.setMaximize()
    ys = []
    for u, v, w in e.tolist():
        z = model.addVar(lb=0.0, ub=1.0, obj=float(w))
        if w > 0:
            model.addCons(z <= x[u] + x[v])
            model.addCons(z <= 2 - x[u] - x[v])
        else:
            model.addCons(z >= x[u] - x[v])
            model.addCons(z >= x[v] - x[u])
        ys.append(z)
    sol = model.createSol()
    for a, b in zip(x, warm):
        model.setSolVal(sol, a, int(b))
    for z, (u, v, _) in zip(ys, e):
        model.setSolVal(sol, z, int(warm[u] != warm[v]))
    need(model.addSol(sol, free=True), "SCIP start")

    def receive(m, elapsed):
        best = m.getBestSol()
        if best is None:
            return
        xval = np.fromiter(
            (int(m.getSolVal(best, v) > 0.5) for v in x), dtype=np.uint8, count=n
        )
        raw = objective(xval, e)
        need(raw >= round(m.getSolObjVal(best)), "LP edge value")
        improved = raw > trace.history[-1][1]
        trace.record(now(trace.clock), raw, lambda: xval)
        if monitor is not None and improved:
            monitor(trace, t)

    class Sink(Eventhdlr):
        def eventinit(self):
            self.model.catchEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)

        def eventexit(self):
            self.model.dropEvent(SCIP_EVENTTYPE.BESTSOLFOUND, self)

        def eventexec(self, event):
            receive(self.model, now(trace.clock))

    model.includeEventhdlr(Sink(), "trace", "best incumbent")
    trace.clock = time.perf_counter()
    if monitor is not None:
        monitor(trace, t)
    model.optimize()
    elapsed = now(trace.clock)
    receive(model, elapsed)
    status = str(model.getStatus())
    need(status in ("optimal", "timelimit"), "SCIP " + status)
    if status == "optimal":
        need(round(model.getObjVal()) == trace.history[-1][1], "SCIP proof")
    out = trace.finish(
        (trace.clock - t) * 1000,
        elapsed,
        budgets,
        warm_ms,
        status=status,
        certified=status == "optimal" and elapsed <= budgets[-1],
        ub=float(model.getDualbound()),
    )
    model.freeProb()
    return out


def check(out, e, warm, budgets, warm_ms):
    need(0 <= warm_ms < budgets[0], "warm start took too long")
    for key in ["search", "total", "sample", "sample_total"]:
        if key not in out:
            continue
        prev = objective(warm, e)
        off = (warm_ms + out["prep_ms"]) if "total" in key else 0
        need(len(out[key]) == len(budgets), "timing grid")
        for cap, row in zip(budgets, out[key]):
            t = row["ms"]
            v = row["v"]
            need(0 <= t <= cap and (t == 0 or t + off <= cap + 1e-7), "late record")
            need(v >= prev and v == objective(restore(row["x"], len(warm)), e), "score")
            prev = v
    for a, b in (("total", "search"), ("sample_total", "sample")):
        if a in out:
            need(
                all(u["v"] <= v["v"] for u, v in zip(out[a], out[b])),
                "time monotonicity",
            )
    return out


def run(method, e, warm, seed, budgets, warm_ms):
    func = native if method in NATIVE else (scip if method == "scip" else cp)
    return check(
        func(method, e, warm, seed, budgets, warm_ms), e, warm, budgets, warm_ms
    )
