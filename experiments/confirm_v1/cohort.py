"""CPU-only fixed cohort, topology audit and independent exact references."""

import csv, io, json, zipfile
from collections import defaultdict
import networkx as nx
from experiments.feedback_study_v1.data import make_case, FAMILIES
from experiments.public_solver_v1.data import ASSETS, bundled_files
from qihc.experiment_runtime.storage import load
from qihc.generic.bounded import validate, objective, violations
from .assets import DATA, MUT, digest

MAIN = {
    "KP": "Choose cargo with the largest combined value that fits the stated weight limit. Each item can be loaded at most once.",
    "MIS": "Select the greatest number of sites. No two sites joined by an edge may both be selected.",
    "MCP": "Find the largest clique. The list contains all missing edges, i.e. pairs that cannot be in the clique together. All other pairs are connected.",
    "MVC": "Place detectors on a minimum number of vertices. Every link must have a detector at one or both ends.",
    "MDS": "Use the fewest beacons such that each vertex hosts one or is directly adjacent to one.",
    "MAXCUT": "Assign each vertex to either side of a divide. Maximize the count of links crossing the divide. The sides may have different sizes.",
}
ALT = {
    "KP": "Under a single capacity constraint, maximize summed item values. Weights consume capacity. Take zero or one copy of each item.",
    "MIS": "Give a maximum independent set of this graph.",
    "MCP": "Return a clique of maximum cardinality. The input gives the complement graph. Its edges are the forbidden pairs.",
    "MVC": "Find a minimum vertex cover of the supplied graph.",
    "MDS": "Find a minimum dominating set (a selected node covers itself and its neighbors).",
    "MAXCUT": "Solve the unweighted maximum cut problem. Count edges with different endpoint labels, without a balance constraint.",
}


class Seen:
    def __init__(self):
        self.g = defaultdict(list)
        self.k = set()

    def insert(self, n, p):
        if "weights" in p:
            k = (p["capacity"], tuple(sorted(zip(p["weights"], p["values"]))))
            if k in self.k:
                return False
            self.k.add(k)
            return True
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(p["pairs"])
        if len(g) != n or nx.number_of_selfloops(g):
            raise ValueError("graph")
        key = tuple(sorted(dict(g.degree()).values()))
        if any(nx.is_isomorphic(g, h) for h in self.g[key]):
            return False
        self.g[key].append(g)
        return True


def prior():
    seen = Seen()
    files = bundled_files(load(ASSETS / "nlco.lock.json"))
    count = 0
    for data in files.values():
        for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
            a = json.loads(row["instance_canonical_json"])
            if "weights" in a:
                seen.insert(
                    len(a["weights"]),
                    dict(
                        weights=a["weights"],
                        values=a["profits"],
                        capacity=a["capacity"],
                    ),
                )
            else:
                e = [[x["u"] - 1, x["v"] - 1] for x in a["edges"]]
                n = a["num_nodes"]
                seen.insert(n, dict(pairs=e))
                if row["task_id"] == "MCP":
                    es = set(tuple(sorted(x)) for x in e)
                    seen.insert(
                        n,
                        dict(
                            pairs=[
                                (i, j)
                                for j in range(n)
                                for i in range(j)
                                if (i, j) not in es
                            ]
                        ),
                    )
            count += 1
    if count != 900:
        raise ValueError(count)
    return seen


def wrap(t, n, p, cid, ds, stage, gold):
    alt = ds != "confirm"
    lead = (ALT if alt else MAIN)[t]
    names = [f"x{i}" for i in range(n)]
    contract = f"Indices are 0 to {n-1}. Use binary x0 through x{n-1} for " + (
        "side labels." if t == "MAXCUT" else "membership (1 means selected)."
    )
    if t == "KP":
        info = dict(weights=p["weights"], values=p["values"], capacity=p["capacity"])
    else:
        info = {("nonedges" if t == "MCP" else "undirected edges"): p["pairs"]}
    body = json.dumps(info, separators=(",", ":"))
    question = "\n".join([contract, body, lead] if alt else [lead, contract, body])
    return dict(
        id=cid,
        dataset=ds,
        question=question,
        variable_names=names,
        stage=stage,
        family=t,
    ), validate(gold)


def generate():
    seen = prior()
    for ds, sizes, limit, base in [
        ("confirm", [14, 18, 22, 26], 50, 26122300),
        ("shift", [16, 24, 30], 10, 27122300),
    ]:
        for f, t in enumerate(FAMILIES):
            for n in sizes:
                j = 0
                for k in range(1000):
                    s = base + f * 100000 + n * 1000 + k
                    row = make_case(t, n, s, ds)
                    payload = json.loads(
                        row["question"].split("json\n")[-1].split("\n")[0]
                    )
                    if not seen.insert(n, payload):
                        continue
                    yield wrap(
                        t,
                        n,
                        payload,
                        f"{ds}_{t}_{n}_{s}",
                        ds,
                        "main" if n < 22 else "scale",
                        row["gold"],
                    )
                    j += 1
                    if j == limit:
                        break
                if j != limit:
                    raise ValueError("dedup")
    if digest(DATA) != MUT:
        raise ValueError("MUTAG")
    with zipfile.ZipFile(DATA) as z:
        ids = list(map(int, z.read("MUTAG/MUTAG_graph_indicator.txt").splitlines()))
        edges = defaultdict(set)
        for line in z.read("MUTAG/MUTAG_A.txt").decode().splitlines():
            a, b = (int(v) - 1 for v in line.split(","))
            i = ids[a]
            off = ids.index(i)
            if ids[b] != i or a == b:
                raise ValueError("MUTAG edge")
            edges[i].add(tuple(sorted([a - off, b - off])))
    if len(edges) != 188:
        raise ValueError("MUTAG count")
    for i, es in sorted(edges.items()):
        n = ids.count(i)
        p = dict(pairs=sorted(es))
        if not seen.insert(n, p):
            continue
        m = make_case("MVC", n, 1, "external")["gold"]
        m["constraints"] = [
            dict(id=f"e{k}", a=[int(j in e) for j in range(n)], op="ge", rhs=1)
            for k, e in enumerate(p["pairs"])
        ]
        yield wrap("MVC", n, p, f"mutag_MVC_{i}", "mutag", "external", m)


def exact(m):
    from pyscipopt import Model, quicksum

    sc = Model()
    sc.hideOutput()
    sc.setIntParam("parallel/maxnthreads", 1)
    x = [sc.addVar(vtype="B") for v in m["variables"]]

    def dot(a):
        return quicksum(w * v for v, w in zip(x, a, strict=True))

    for r in m["constraints"]:
        lhs = dot(r["a"])
        sc.addCons(lhs <= r["rhs"] if r["op"] == "le" else lhs >= r["rhs"])
    o = m["objective"]
    val = dot(o["linear"])
    for i, j, w in o["quadratic"]:
        y = sc.addVar(vtype="B")
        sc.addCons(y <= x[i])
        sc.addCons(y <= x[j])
        sc.addCons(y >= x[i] + x[j] - 1)
        val += w * y
    sc.setObjective(val, "maximize" if o["sense"] == "max" else "minimize")
    sc.optimize()
    if str(sc.getStatus()) != "optimal":
        raise RuntimeError("reference")
    a = [round(sc.getVal(v)) for v in x]
    z = round(sc.getObjVal())
    if violations(m, a).sum() or abs(float(objective(m, a)) - z) > 1e-6:
        raise ValueError("reference witness")
    return dict(gold=m, optimum=z, x=a)
