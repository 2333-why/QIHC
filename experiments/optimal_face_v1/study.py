"""Members of the generated optimum set that pass and fail the original task.

No queries feed back into inference or solution selection. Require the original
solver comparison to be fully sealed before opening reference values.
"""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from qihc.generic.bounded import objective, violations, validate
from qihc.generic.solver_baselines import cp_sat
from experiments.solver_feedback_v1 import study as paired_run
from experiments.blind_transfer_v1.common import (
    BASE,
    digest,
    load,
    require,
    value_digest,
    worker_lock,
    pred,
    decision,
)
from experiments.blind_transfer_v1.replay import sealed
from experiments.contract_feedback_v1.projection import project
from experiments.confirm_v1.score import bits
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm

ROOT = BASE / "results/E005-1.109-110_faces" / "certified"
ARMS = ("before", "after")
RULES = ("all", "any")
STATES = ("all", "mixed", "none", "invalid", "infeasible")
SECONDS = 30.0


def literal(model, x, row):
    a = sum(int(v) * y for v, y in zip(row["a"], x, strict=True))
    b = int(row["rhs"])
    flag = model.NewBoolVar("row")
    pos, neg = {"le": (a <= b, a > b), "ge": (a >= b, a < b), "eq": (a == b, a != b)}[
        row["op"]
    ]
    model.Add(pos).OnlyEnforceIf(flag)
    model.Add(neg).OnlyEnforceIf(flag.Not())
    return flag


def score(model, x, m, products):
    obj = m["objective"]
    v = sum(int(w) * y for w, y in zip(obj["linear"], x, strict=True))
    for i, j, w in obj["quadratic"]:
        k = tuple(sorted((i, j)))
        if k not in products:
            z = model.NewBoolVar("product")
            model.AddMultiplicationEquality(z, [x[i], x[j]])
            products[k] = z
        v += int(w) * products[k]
    return v


def optimal(m, y, value):
    return (
        y is not None
        and not np.any(violations(m, y))
        and float(objective(m, y)) == value
    )


def query(m, value, ref, positive):
    from ortools.sat.python import cp_model

    cp = cp_model.CpModel()
    x = [cp.NewBoolVar("x" + str(i)) for i in range(len(m["variables"]))]
    products = {}
    for r in m["constraints"]:
        cp.Add(literal(cp, x, r) == 1)
    cp.Add(score(cp, x, m, products) == int(value))
    g = ref["gold"]
    good = [literal(cp, x, r) for r in g["constraints"]]
    cost = score(cp, x, g, products)
    flag = cp.NewBoolVar("optimal")
    target = int(ref["optimum"])
    cp.Add(cost == target).OnlyEnforceIf(flag)
    cp.Add(cost != target).OnlyEnforceIf(flag.Not())
    good.append(flag)
    if positive:
        cp.AddBoolAnd(good)
    else:
        cp.AddBoolOr([b.Not() for b in good])
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 17
    solver.parameters.max_time_in_seconds = SECONDS
    status = solver.Solve(cp)
    require(
        status in (cp_model.OPTIMAL, cp_model.INFEASIBLE),
        "unresolved " + solver.StatusName(status),
    )
    if status == cp_model.INFEASIBLE:
        return None
    y = [int(solver.Value(bit)) for bit in x]
    require(
        optimal(m, y, value) and bool(bits(ref, y)[0]) == positive, "invalid witness"
    )
    return y


def extreme(m, value, ref, positive):
    """Optimize the best or worst original cost over generated optima.

    For unconstrained originals every assignment is feasible. The maximum
    variation of the original score is bounded by the sum of the absolute
    coefficients. Multiplying the generated objective by one more than that
    sum makes its unit gap dominate any secondary change. Combine coefficients
    before solving to avoid two almost identical hard equality constraints.
    """
    from ortools.sat.python import cp_model

    gold = ref["gold"]
    require(not gold["constraints"] and not gold["logic"], "requires a free original")
    cp = cp_model.CpModel()
    x = [cp.NewBoolVar("x" + str(j)) for j in range(len(m["variables"]))]
    for r in m["constraints"]:
        cp.Add(literal(cp, x, r) == 1)
    a = gold["objective"]
    bound = sum(map(abs, a["linear"])) + sum(abs(c) for _, _, c in a["quadratic"])

    def sign(p):
        return 1 if p["objective"]["sense"] == "max" else -1

    products = {}
    primary = sign(m) * score(cp, x, m, products)
    secondary = sign(gold) * score(cp, x, gold, products)
    cp.Maximize((bound + 1) * primary + (1 if positive else -1) * secondary)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = SECONDS
    solver.parameters.random_seed = 17
    status = solver.Solve(cp)
    require(status == cp_model.OPTIMAL, "unresolved lexicographic optimum")
    y = [int(solver.Value(v)) for v in x]
    require(optimal(m, y, value), "first objective changed")
    return y if bool(bits(ref, y)[0]) == positive else None


def certificate(m, ref):
    if m is None:
        return dict(state="invalid")
    for v in (m, ref["gold"]):
        validate(v)
        require(
            not v["logic"]
            and all((b["lower"], b["upper"]) == (0, 1) for b in v["variables"]),
            "binary scope",
        )
    require(
        len(m["variables"]) == len(ref["gold"]["variables"])
        and ref["optimum"] == int(ref["optimum"]),
        "integer task",
    )
    best = cp_sat.solve(m, seconds=SECONDS, seed=17, include_build=True)
    if best["status"] == "INFEASIBLE":
        return dict(state="infeasible")
    require(
        best["optimality_proven"] and best["feasible"], "unresolved generated optimum"
    )
    val = int(best["objective"])
    require(val == best["objective"] and optimal(m, best["x"], val), "integer optimum")
    test = query if ref["gold"]["constraints"] else extreme
    yes = test(m, val, ref, True)
    no = test(m, val, ref, False)
    require(yes is not None or no is not None, "empty optimum set")
    state = "none" if yes is None else "all" if no is None else "mixed"
    return dict(state=state, value=val, yes=yes, no=no)


def check(m, ref, cert, x):
    if cert["state"] in ("invalid", "infeasible"):
        require(x is None, "unexpected feasible decision")
        return
    require(optimal(m, x, cert["value"]), "solver did not achieve the certified value")
    hit = bits(ref, x)[0]
    lo, hi = indicator(cert["state"])
    require(lo <= hit <= hi, "decision outside certified range")


def indicator(state):
    require(state in STATES, "class")
    return int(state == "all"), int(state in ("all", "mixed"))


def locate(t, i):
    return ROOT / t / "proofs" / (i + ".json")


def certify(task):
    t, c, ref, pred_sha, out_sha, old_sha, lock = task
    i = c["id"]
    p = locate(t, i)
    if p.is_file():
        z = load(p)
        require(z["lock"] == lock and z["id"] == i, "old proof")
        return digest(p)
    path = paired_run.prior.folder(t)[0] / (i + ".json")
    sol = paired_run.output(t, i)
    require(digest(path) == pred_sha and digest(sol) == out_sha, "sealed inputs")
    records = load(sol)
    raw = load(path)["value"]["model"]
    fixed, _ = project(c["question"], raw)
    cache = {}
    pair = {}
    tie = {}
    for name, model in zip(ARMS, (raw, fixed), strict=True):
        candidates = {k: records["choices"][name][k][0] for k in paired_run.EXACT}
        if t == "fresh":
            a = decision(t, c)
            require(digest(a) == old_sha, "scipy decision")
            candidates["scipy"] = load(a)["exact"][
                "highs_raw" if name == "before" else "highs"
            ]
        h = value_digest(model)
        if h not in cache:
            cache[h] = certificate(model, ref)
        pair[name] = cache[h]
        for x in candidates.values():
            check(model, ref, pair[name], x)
        v = candidates["highs"]
        tie[name] = {
            k: [int(v != x), bits(ref, v)[0] - bits(ref, x)[0]]
            for k, x in candidates.items()
            if k != "highs"
        }
    return sealed(p, dict(lock=lock, id=i, proofs=pair, comparisons=tie))


def overview(rows, tests):
    def flags(name):
        return np.array([indicator(r[name]) for r in rows])

    a = flags("before")
    b = flags("after")
    groups = {k: {u: sum(r[k] == u for r in rows) for u in STATES} for k in ARMS}
    transitions = Counter(r["before"] + "-" + r["after"] for r in rows)
    d = b - a
    result = dict(
        n=len(rows),
        groups=groups,
        transitions=dict(transitions),
        worst=int((b[:, 0] - a[:, 1]).sum()),
        best=int((b[:, 1] - a[:, 0]).sum()),
    )
    if tests:
        q = {}
        for j, k in enumerate(RULES):
            v = d[:, j]
            q[k] = dict(
                **paired(rows, v), gains=int((v > 0).sum()), losses=int((v < 0).sum())
            )
        holm(list(q.values()))
        result["tests"] = q
    return result


def evaluate(t):
    cs, config, _, ps, old = paired_run.source(t)
    base = paired_run.ROOT / t
    f = load(base / "frozen.json")
    report = load(base / "report.json")
    require(
        f["lock"] == config
        and f["files"] == {c["id"]: digest(paired_run.output(t, c["id"])) for c in cs},
        "all solvers",
    )
    require(
        report["source"] == digest(base / "frozen.json")
        and report["rows"] == digest(base / "rows.json"),
        "solver report",
    )
    loc = paired_run.first.OUT if t == "fresh" else paired_run.second.DATA
    ff = loc / "references.json"
    require(digest(ff) == load(loc / "manifest.json")["references"], "reference checks")
    refs = load(ff)
    setting = dict(
        tag=t,
        solver=digest(base / "report.json"),
        references=digest(ff),
        seconds=SECONDS,
        module=digest(Path(__file__)),
        input_module=digest(Path(paired_run.__file__)),
    )
    key = value_digest(setting)
    cs = [c for c in cs if c["dataset"] == "novel"]
    require(len(cs) == (432 if t == "fresh" else 288), "scope")
    args = [
        (t, c, refs[c["id"]], ps[c["id"]], f["files"][c["id"]], old.get(c["id"]), key)
        for c in cs
    ]
    files = {}
    with ProcessPoolExecutor(6) as pool:
        for c, h in zip(cs, pool.map(certify, args, chunksize=2), strict=True):
            files[c["id"]] = h
            if len(files) % 48 == 0:
                print("PROOFS", len(files), flush=True)
    frozen = sealed(ROOT / t / "frozen.json", dict(setting=setting, files=files))
    rows = []
    diffs = {}
    for c in cs:
        i = c["id"]
        path = locate(t, i)
        require(digest(path) == files[i], "proof digest")
        v = load(path)
        rows.append(
            dict(
                id=i,
                family=c["family"],
                **{k: w["state"] for k, w in v["proofs"].items()},
            )
        )
        for a, items in v["comparisons"].items():
            for k, (changed, q) in items.items():
                m = diffs.setdefault(a + "." + k, dict(different=0, win=0, loss=0))
                m["different"] += changed
                m["win"] += int(q > 0)
                m["loss"] += int(q < 0)
    allsets = {"novel": overview(rows, True)}
    for k in sorted({r["family"] for r in rows}):
        allsets[k] = overview([r for r in rows if r["family"] == k], False)
    y = allsets["novel"]
    print(
        "REPORT",
        t,
        sealed(
            ROOT / t / "report.json",
            dict(source=frozen, rows=rows, groups=allsets, contrasts=diffs),
        ),
    )
    print(y)
    print(diffs)


if __name__ == "__main__":
    (tag,) = sys.argv[1:]
    require(tag in paired_run.LABELS, "label")
    with worker_lock(ROOT / tag / "study.lock"):
        evaluate(tag)
