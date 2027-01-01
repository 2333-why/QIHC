"""Independent exact references for switched links, never imported by the search."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from ortools.sat.python import cp_model
import ortools

from experiments.meaning_factor_v1.audit import optimum as eliminate
from . import design as d
from .design import need, digest, sealed, worker_lock


def value(g, x, t):
    return sum(
        ((x >> i) ^ (x >> j) ^ (t * (a in g["mixed"]))) & 1
        for a, (i, j) in enumerate(g["edges"])
    )


def subdivide(g):
    # A two-edge path scores two on equal switches and one otherwise.
    n = g["n"]
    edges = []
    for a, (i, j) in enumerate(g["edges"]):
        if a in g["mixed"]:
            edges.extend([(i, n), (j, n)])
            n += 1
        else:
            edges.append((i, j))
    best, _ = eliminate(n, edges)
    return best - len(g["mixed"])


def solve(g):
    model = cp_model.CpModel()
    x = [model.new_bool_var("x%d" % j) for j in range(g["n"])]
    y = [model.new_bool_var("y%d" % a) for a in range(len(g["edges"]))]
    for a, (i, j) in enumerate(g["edges"]):
        model.add_bool_xor([x[i], x[j], y[a] if a in g["mixed"] else y[a].Not()])
    model.add(x[0] == 0)
    model.maximize(sum(y))
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = 158
    status = solver.solve(model)
    need(status == cp_model.OPTIMAL, "proof required")
    mask = sum(int(solver.value(v)) << i for i, v in enumerate(x))
    best = value(g, mask, 1)
    need(
        abs(best - solver.objective_value) < 1e-7
        and abs(best - solver.best_objective_bound) < 1e-7,
        "closed certificate",
    )
    return best, mask


def exact(job):
    key, g, base = job
    best, mask = solve(g)
    need(
        subdivide(g) == best and eliminate(g["n"], g["edges"])[0] == base,
        "two objectives",
    )
    return key, dict(same=base, opposite=best, assignment=mask)


def run():
    with worker_lock(d.ROOT / "reference.lock"):
        gs, _ = d.source()
        with ZipFile(d.BASE) as z:
            base = {r["graph"]: int(r["optimum"]) for r in d.prior.read(z, "graphs")}
        jobs = [(k, g, base[k]) for k, g in sorted(gs.items())]
        out = {}
        with ProcessPoolExecutor(2) as pool:
            for k, r in pool.map(exact, jobs):
                out[k] = r
                if not len(out) % 96:
                    print("PROVED", len(out), flush=True)
        result = dict(
            panel=digest(d.LOCK),
            ortools=ortools.__version__,
            code=digest(Path(__file__)),
            values=out,
        )
        print("REFERENCE", sealed(d.REFERENCES, result))


if __name__ == "__main__":
    run()
