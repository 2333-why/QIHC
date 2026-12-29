"""Fix each decoder output and change only its structural feedback.

The workers receive a model, case identifier, backend and seed. The original
task, its optimum and all comparison scores are absent from their inputs.
"""

from pathlib import Path
import sys
import numpy as np
from qihc.generic.solver_baselines.isolation import BackendPools, ensure_backend
from experiments.blind_transfer_v1 import common as first
from experiments.blind_transfer_v1.common import (
    BASE,
    SEEDS,
    digest,
    load,
    require,
    value_digest,
    worker_lock,
)
from experiments.blind_transfer_v1.replay import sealed
from experiments.classical_comparison_v1 import study as classic
from experiments.classical_comparison_v1.algorithms import METHODS, EXACT, run
from experiments.structural_policy_v1 import cohort as second, evaluate as prior
from experiments.contract_feedback_v1.projection import project
from experiments.confirm_v1.score import bits
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm

ROOT = BASE / "results/E005-1.107-108_solvers"
FOLLOW = "69f68410c9d3f6fd8fd379ae084f9ec72e1c74ded09b32ebe7e0ea6f0c810ded"
ARCHIVE = "ee0813ada730fcd5b2189963dd6d6813276f8bfc13899c28f8b6455df6dd14bd"
LABELS = ("fresh", "q32", "q4")
BACKENDS = ("sampling", "cp_sat", "highs", "scip")


def source(t):
    require(t in LABELS, "invalid tag")
    if t == "fresh":
        require(digest(first.MAN) == classic.EXPECTED, "manifest")
        cs = first.inputs()[1]
        path = classic.OUT / "frozen.json"
        require(digest(path) == ARCHIVE, "frozen 203")
        f = load(path)
        require(f["lock"] == classic.verify()[1], "203 solver version")
        files = f["hashes"]
    else:
        require(digest(second.MAN) == FOLLOW, "cohort")
        cs, info, _ = prior.tasks(t)
        path = second.OUT / t / "frozen.json"
        f = load(path)
        require(f["config"] == info, "205 config")
        files = {c["id"]: f["files"][t + "/" + c["id"]] for c in cs}
    key, pred, old = prior.snapshot(t, cs)
    require(set(files) == set(pred) == {c["id"] for c in cs}, "case coverage")
    lock = dict(
        tag=t,
        writer=key,
        reference_one=classic.EXPECTED if t == "fresh" else FOLLOW,
        decisions=digest(path),
        engines=classic.code(),
        seeds=list(SEEDS),
        module=digest(Path(__file__)),
        version=digest(Path(prior.__file__)),
    )
    return cs, lock, files, pred, old


def saved(t, c, h, prev):
    cid = c["id"]
    if t == "fresh":
        p = classic.path(cid)
        require(digest(p) == h, "203 state")
        d = load(p)
        require(d["id"] == cid, "classical id")
        fixed = {k: [u["x"] for u in a] for k, a in d["outputs"]["predicted"].items()}
        p = first.decision(t, c)
        require(digest(p) == prev, "171 state")
        row = load(p)
        require(row["out"]["full"] == fixed["guided"], "171 rerun")
        return {"guided": row["out"]["raw"]}, fixed
    path = prior.path(t, t, cid)
    require(digest(path) == h, "205 state")
    obj = load(path)
    require(obj["id"] == cid, "structural id")
    return {}, {k: obj["answers"][k] for k in ("ga", "tabu", "guided")}


def plan(pair, cache):
    """Use the common answer in both arms whenever no edit was made."""
    tasks = {}
    same = value_digest(pair["before"]) == value_digest(pair["after"])
    for k in METHODS:
        if same:
            if k in cache["before"] and k in cache["after"]:
                require(cache["before"][k] == cache["after"][k], "identical draft")
            if k in cache["before"]:
                cache["after"][k] = cache["before"][k]
            if k in cache["after"]:
                cache["before"][k] = cache["after"][k]
            sides = ["after"]
        else:
            sides = ["before", "after"]
        for side in sides:
            if k in cache[side]:
                continue
            if pair[side] is None:
                cache[side][k] = [None] * len(classic.trials(k))
            else:
                tasks.setdefault(k if k in EXACT else "sampling", []).append((side, k))
    return same, tasks


def worker(cid, backend, pair, todo):
    ensure_backend(backend)
    return [
        (side, k, [run(pair[side], cid, s, k)["x"] for s in classic.trials(k)])
        for side, k in todo
    ]


def merge(cache, same, answers):
    for side, k, x in answers:
        require(k not in cache[side], "attempt duplication")
        cache[side][k] = x
    if same:
        cache["before"] = cache["after"].copy()
    for q in cache.values():
        require(
            set(q) == set(METHODS)
            and all(len(v) == len(classic.trials(k)) for k, v in q.items()),
            "attempt coverage",
        )
    return cache


def output(t, i):
    return ROOT / t / "choices" / (i + ".json")


def replay(t):
    cs, lock, files, ps, old = source(t)
    key = value_digest(lock)
    pending = {}
    done = {}
    with BackendPools(BACKENDS, 6) as pools:
        for c in cs:
            i = c["id"]
            p = output(t, i)
            if p.exists():
                z = load(p)
                require(z["binding"] == key and z["id"] == i, "restart")
                done[i] = digest(p)
                continue
            path = prior.folder(t)[0] / (i + ".json")
            require(digest(path) == ps[i], "prediction")
            record = load(path)
            require(record["case_id"] == i, "id")
            a = record["value"]["model"]
            b, _ = project(c["question"], a)
            pair = dict(before=a, after=b)
            u, w = saved(t, c, files[i], old.get(i))
            cache = dict(before=u, after=w)
            same, todo = plan(pair, cache)
            calls = [pools.submit(k, worker, i, k, pair, j) for k, j in todo.items()]
            pending[i] = cache, same, calls
        for i, (cache, same, calls) in pending.items():
            choices = merge(cache, same, [x for c in calls for x in c.result()])
            done[i] = sealed(
                output(t, i), dict(binding=key, id=i, changed=not same, choices=choices)
            )
            if len(done) % 48 == 0:
                print("DONE", t, len(done), flush=True)
    done = {c["id"]: done[c["id"]] for c in cs}
    print("FROZEN", t, sealed(ROOT / t / "frozen.json", dict(lock=lock, files=done)))


def aggregate(rows, tests):
    def mat(a, k, metric):
        return np.array([r[a][metric][k] for r in rows], dtype=int)

    result = dict(n=len(rows), changed=sum(r["changed"] for r in rows))
    for a in ("before", "after"):
        result[a] = {
            m: {k: mat(a, k, m).sum(0).tolist() for k in METHODS}
            for m in ("hits", "feasible")
        }
    if tests:
        z = {}
        for k in METHODS:
            d = mat("after", k, "hits") - mat("before", k, "hits")
            z[k] = dict(
                **paired(rows, d.mean(1)),
                gains=int((d > 0).sum()),
                losses=int((d < 0).sum()),
                by_seed=d.sum(0).tolist(),
            )
        holm(list(z.values()))
        result["tests"] = z
    return result


def report(t):
    cs, lock, *_ = source(t)
    p = ROOT / t / "frozen.json"
    f = load(p)
    require(
        f["lock"] == lock
        and f["files"] == {c["id"]: digest(output(t, c["id"])) for c in cs},
        "sealed set",
    )
    loc = first.OUT if t == "fresh" else second.DATA
    ff = loc / "references.json"
    require(
        digest(ff) == load(loc / "manifest.json")["references"], "reference checksum"
    )
    refs = load(ff)
    rows = []
    for c in cs:
        i = c["id"]
        d = load(output(t, i))
        require(d["id"] == i and d["binding"] == value_digest(lock), "row key")
        r = dict(
            id=i, dataset=c["dataset"], family=c["family"], changed=int(d["changed"])
        )
        for arm in ("before", "after"):
            items = d["choices"][arm]
            q = {k: [bits(refs[i], x) for x in items[k]] for k in METHODS}
            r[arm] = {
                key: {k: [x[j] for x in q[k]] for k in METHODS}
                for j, key in enumerate(("hits", "feasible"))
            }
        require(r["changed"] or r["before"] == r["after"], "unchanged")
        rows.append(r)
    groups = {}
    for ds, n in (first.COUNT if t == "fresh" else {"novel": 288}).items():
        rr = [r for r in rows if r["dataset"] == ds]
        require(len(rr) == n, "coverage")
        groups[ds] = aggregate(rr, ds == "novel")
        for k in sorted({r["family"] for r in rr}):
            groups[ds + "." + k] = aggregate([r for r in rr if r["family"] == k], False)
    n = groups["novel"]
    print(t, "CHANGED", n["changed"])
    print(
        "REPORT",
        t,
        sealed(
            ROOT / t / "report.json",
            dict(
                source=digest(p),
                rows=sealed(ROOT / t / "rows.json", rows),
                groups=groups,
            ),
        ),
    )
    for k, v in n["tests"].items():
        print(
            k,
            *[sum(n[a]["hits"][k]) for a in ("before", "after")],
            v["gains"],
            v["losses"],
            round(v["holm"], 5),
        )


if __name__ == "__main__":
    (tag,) = sys.argv[1:]
    require(tag in LABELS, "tag")
    with worker_lock(ROOT / tag / "run.lock"):
        replay(tag)
        report(tag)
