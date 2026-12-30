"""Recover a timed study when SCIP fails to poll its internal stopping time.

The integer model, options, seed, start and single-core deadline are unchanged.
A child process streams every improvement before it can block again.
A wall-time backstop ends an overrun, never credits a late solution or bound,
and never rewrites any completed measurement.
"""

import argparse
import io, json, os, sys, time, subprocess
from pathlib import Path
import numpy as np
from experiments.scale_cut_v1.engines import (
    check,
    need,
    scip,
    Trace,
    restore,
    snapshot,
    objective,
)
from experiments.scale_cut_v1 import study as base
from qihc.experiment_runtime.storage import digest, worker_lock
from .study import get_plan, environment, cases, inputs
from .timed import run, ARMS, BUDGETS

FIRST = "0d6a72f6b43116e3f682e814512d410d53a49f04"
LEGACY = "d3e56b992ffd5e22edb1f00ee7ddf92a58526d6d54f4e2b13192e1918076c91b"
WATCHED = "64e895dafda604d407a3c5ae0d170bd3f104e700620377b4c703f38002bff889"
GRACE = 45
STACK = 64 * 1024 * 1024


def isolated():
    """One solver thread with a larger native stack on recursive instances."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    threading.stack_size(STACK)
    # The main thread only joins. Pinning, build and solver clocks remain in child.
    with ThreadPoolExecutor(max_workers=1) as worker:
        worker.submit(child).result()


def send(d):
    sys.stdout.buffer.write(json.dumps(d, allow_nan=False).encode("ascii") + b"\n")
    sys.stdout.buffer.flush()


def child():
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as d:
        base.pin(int(d["core"]))
        e = d["e"]
        warm = d["warm"]
        budgets = d["budgets"].tolist()
        warm_ms = float(d["warm_ms"])
        seed = int(d["seed"])

    def monitor(trace, t):
        when, v, x = trace.history[-1]
        if when == 0:
            send(dict(start=trace.clock, prep_ms=(trace.clock - t) * 1000.0))
        elif when <= budgets[-1]:
            send(dict(point=snapshot(v, when, x)))

    padded = budgets + [budgets[-1] + 1350]
    r = scip("scip", e, warm, seed, padded, warm_ms, monitor=monitor)
    for key in ("search", "total"):
        r[key].pop()
    r["certified"] = r["certified"] and r["solve_ms"] <= budgets[-1]
    if not r["certified"]:
        r["ub"] = None
    send(dict(result=r))


def harvest(events, stopped, e, warm, budgets, warm_ms):
    need(events and "start" in events[0], "SCIP did not start")
    trace = Trace(warm, e)
    prep = events[0]["prep_ms"]
    for item in events[1:]:
        if "result" in item:
            continue
        p = item["point"]
        x = restore(p["x"], len(warm))
        need(
            trace.history[-1][0] <= p["ms"] <= budgets[-1]
            and p["v"] == objective(x, e)
            and p["v"] > trace.history[-1][1],
            "SCIP stream",
        )
        trace.record(p["ms"], p["v"], lambda: x)
    if "result" in events[-1]:
        r = events[-1]["result"]
        need(r["prep_ms"] == prep, "build timer")
    else:
        need(stopped is not None, "incomplete output")
        elapsed = (stopped - events[0]["start"]) * 1000.0
        need(elapsed >= budgets[-1] + 1000, "watchdog before full time")
        r = trace.finish(
            prep,
            elapsed,
            budgets,
            warm_ms,
            status="EXTERNAL_STOP",
            certified=False,
            ub=None,
        )
    need(r["solve_ms"] >= budgets[-1] or r["certified"], "incomplete solver time")
    # A regular exit must agree with the strictly in-time callback stream.
    copy = trace.finish(prep, r["solve_ms"], budgets, warm_ms)
    need(all(copy[k] == r[k] for k in ("search", "total")), "stream mismatch")
    r.update(
        limit_ms=budgets[-1] + 1350, guard_s=GRACE, streamed=True, thread_stack=STACK
    )
    return check(r, e, warm, budgets, warm_ms)


def watched(a, e, warm, seed, budgets, warm_ms):
    if a != "scip":
        return run(a, e, warm, seed, budgets, warm_ms)
    if os.name == "nt":
        import psutil

        cores = psutil.Process().cpu_affinity()
    else:
        cores = list(os.sched_getaffinity(0))
    need(len(cores) == 1, "single core")
    buf = io.BytesIO()
    np.savez(
        buf, e=e, warm=warm, seed=seed, budgets=budgets, warm_ms=warm_ms, core=cores[0]
    )
    args = [sys.executable, "-m", "experiments.scale_transfer_v1.guard", "child"]
    p = subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    stopped = None
    try:
        raw, err = p.communicate(buf.getvalue(), timeout=GRACE + budgets[-1] / 1000.0)
    except subprocess.TimeoutExpired:
        stopped = time.perf_counter()
        p.kill()
        raw, err = p.communicate()
    except BaseException:
        p.kill()
        p.communicate()
        raise
    if p.returncode and not stopped:
        raise RuntimeError(
            str(p.returncode) + " " + err.decode(errors="replace")[-1600:]
        )
    events = [json.loads(line) for line in raw.splitlines()]
    out = harvest(events, stopped, e, warm, budgets, warm_ms)
    if out["status"] == "EXTERNAL_STOP":
        print(
            base.stamp(),
            "SCIP external cutoff after",
            round(out["solve_ms"], 1),
            "ms",
            flush=True,
        )
    return out


def drive(study, j):
    root, c, p, h = get_plan(study)
    need(0 <= j < len(p["cores"]), "worker id")
    core = p["cores"][j]
    with worker_lock(root / f"worker-{j}.lock"):
        env = environment(core)
        old = p["env"]
        # Only the optional callback hook and Git revision may differ on resume.
        need(
            env["files"]["engines.py"] == WATCHED
            and (
                env == old
                or (
                    old["head"] == FIRST
                    and old["files"]["engines.py"] == LEGACY
                    and env
                    == dict(
                        old,
                        head=env["head"],
                        files=dict(old["files"], **{"engines.py": WATCHED}),
                    )
                )
            ),
            "guard version or environment mismatch",
        )
        meta = dict(
            plan=h,
            shard=j,
            env=env,
            guard=digest(Path(__file__)),
            grace_s=GRACE,
            thread_stack=STACK,
        )
        receipt = base.seal(root / f"guard-stack-{j}.json", meta)
        print(base.stamp(), "GUARDED", h, j, receipt, flush=True)
        base.freeze(ARMS)
        results = []
        jobs = cases(p, j)
        for item, s in jobs:
            n, e = inputs(p, c, item)
            results.append(
                base.instance(
                    root,
                    h,
                    item["id"],
                    s,
                    n,
                    e,
                    ARMS,
                    BUDGETS,
                    core,
                    runner=watched,
                    quiet=True,
                )
            )
            print(base.stamp(), "TRIAL", len(results), "/", len(jobs), flush=True)
        print(
            base.stamp(),
            "DONE",
            j,
            base.seal(root / f"done-{j}.json", dict(plan=h, items=results)),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=["child", "lift", "gset"])
    p.add_argument("--shard", type=int, default=0)
    args = p.parse_args()
    if args.study == "child":
        isolated()
    else:
        drive(args.study, args.shard)
