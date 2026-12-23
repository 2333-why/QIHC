"""Independent CPU cross-check from published question payloads, without the IR."""

import json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from ortools.sat.python import cp_model
from ..common import OUT, MAN, load, save, digest


def solve(c):
    n = len(c["variable_names"])
    p = json.loads(next(s for s in c["question"].splitlines() if s.startswith("{")))
    t = c["family"]
    m = cp_model.CpModel()
    x = [m.new_bool_var(str(i)) for i in range(n)]
    if t == "KP":
        m.add(sum(a * b for a, b in zip(x, p["weights"], strict=True)) <= p["capacity"])
        m.maximize(sum(a * b for a, b in zip(x, p["values"], strict=True)))
    else:
        e = p["nonedges" if t == "MCP" else "undirected edges"]
        if t == "MAXCUT":
            y = [m.new_bool_var(f"y{i}") for i in range(len(e))]
            for z, (a, b) in zip(y, e, strict=True):
                m.add_bool_xor([x[a], x[b], z.Not()])
            m.maximize(sum(y))
        elif t == "MDS":
            for i in range(n):
                m.add_bool_or(
                    [x[i]] + [x[b if a == i else a] for a, b in e if i in (a, b)]
                )
            m.minimize(sum(x))
        elif t == "MVC":
            for i, j in e:
                m.add_bool_or([x[i], x[j]])
            m.minimize(sum(x))
        else:
            if t not in ("MCP", "MIS"):
                raise ValueError(t)
            for i, j in e:
                m.add_at_most_one([x[i], x[j]])
            m.maximize(sum(x))
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.random_seed = 17
    if s.solve(m) != cp_model.OPTIMAL:
        raise RuntimeError(c["id"])
    return round(s.objective_value)


if __name__ == "__main__":
    m = load(MAN)
    for name in ("cases", "references"):
        if digest(OUT / (name + ".json")) != m[name]:
            raise ValueError("input")
    cases = load(OUT / "cases.json")
    refs = load(OUT / "references.json")
    counts = Counter()
    bad = []
    with ProcessPoolExecutor(6) as pool:
        for c, v in zip(cases, pool.map(solve, cases, chunksize=5), strict=True):
            if v != refs[c["id"]]["optimum"]:
                bad.append(c["id"])
            counts[c["dataset"]] += 1
    result = dict(manifest=digest(MAN), counts=counts, mismatch=bad)
    print(result)
    if bad:
        sys.exit(1)
    save(OUT / "independent_check.json", result)
