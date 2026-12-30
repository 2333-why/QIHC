"""MIP with a fixed first vertex, two inequalities per edge, and a complete start.

highspy and OR-Tools are kept in separate processes. Only model creation and
solver execution enter their respective clocks. Pinning is repeated on Windows.
"""

import io, json, sys, time
import numpy as np
import highspy as hp
from experiments.scale_cut_v1.engines import Trace, need, now, objective
from experiments.scale_cut_v1.study import pin


def solve(e, warm, seed, budgets, warm_ms):
    trace = Trace(warm, e)
    n, m = len(warm), len(e)
    start = time.perf_counter()
    h = hp.Highs()

    def ok(z):
        need(z == hp.HighsStatus.kOk, "HiGHS input " + str(z))

    for k, v in dict(
        output_flag=False,
        threads=1,
        random_seed=int(seed),
        parallel="off",
        mip_rel_gap=0.0,
        mip_abs_gap=0.0,
        time_limit=(budgets[-1] + 100.0) / 1000.0,
    ).items():
        ok(h.setOptionValue(k, v))
    lp = hp.HighsLp()
    lp.num_col_ = n + m
    lp.num_row_ = 2 * m
    lp.sense_ = hp.ObjSense.kMaximize
    i, j, w = e.T
    lp.col_cost_ = np.r_[np.zeros(n), w]
    lp.col_lower_ = np.zeros(n + m)
    lp.col_upper_ = np.r_[0.0, np.ones(n + m - 1)]
    lp.integrality_ = [hp.HighsVarType.kInteger] * n + [hp.HighsVarType.kContinuous] * m
    # positive: z <= x+y and z <= 2-x-y. negative: z >= x-y and z >= y-x.
    pos = w > 0
    lp.row_lower_ = np.full(2 * m, -hp.kHighsInf)
    lp.row_upper_ = np.column_stack((np.zeros(m), 2.0 * pos)).ravel()
    a = lp.a_matrix_
    a.format_ = hp.MatrixFormat.kRowwise
    a.start_ = np.arange(0, 6 * m + 1, 3, dtype=np.int32)
    a.index_ = np.repeat(
        np.column_stack((i, j, np.arange(n, n + m, dtype=np.int32))), 2, axis=0
    ).ravel()
    a.value_ = np.where(
        pos[:, None],
        [-1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0, -1.0, 1.0, -1.0],
    ).ravel()
    ok(h.passModel(lp))
    xy = np.r_[warm, (warm[i] != warm[j])].astype(np.float64)
    ok(h.setSolution(n + m, np.arange(n + m, dtype=np.int32), xy))

    def receive(vals):
        vec = np.asarray(vals)[:n]
        need(len(vec) == n and np.max(abs(vec - np.rint(vec))) < 1e-4, "nonintegral")
        x = (vec > 0.5).astype(np.uint8)
        v = objective(x, e)
        trace.record(now(trace.clock), v, lambda: x)

    def event(ev):
        receive(ev.data_out.mip_solution)

    h.cbMipImprovingSolution.subscribe(event)
    trace.clock = time.perf_counter()
    run = h.run()
    elapsed = now(trace.clock)
    status = h.getModelStatus()
    optimal = status == hp.HighsModelStatus.kOptimal
    need(
        run != hp.HighsStatus.kError
        and (optimal or status == hp.HighsModelStatus.kTimeLimit),
        "HiGHS status " + str(status),
    )
    sol = h.getSolution()
    if sol.value_valid:
        receive(sol.col_value)
        need(trace.history[-1][1] >= round(h.getObjectiveValue()), "violated link")
    if optimal:
        need(
            sol.value_valid and trace.history[-1][1] == round(h.getObjectiveValue()),
            "HiGHS optimum",
        )
    return trace.finish(
        1000 * (trace.clock - start),
        elapsed,
        budgets,
        warm_ms,
        status=h.modelStatusToString(status),
        certified=bool(optimal and elapsed <= budgets[-1]),
        ub=float(h.getObjectiveValue()) if optimal and elapsed <= budgets[-1] else None,
        backend=hp.Highs().version(),
    )


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as d:
        pin(int(d["core"]))
        print(
            json.dumps(
                solve(
                    d["e"],
                    d["warm"],
                    int(d["seed"]),
                    d["budgets"].tolist(),
                    float(d["warm_ms"]),
                ),
                allow_nan=False,
            )
        )
