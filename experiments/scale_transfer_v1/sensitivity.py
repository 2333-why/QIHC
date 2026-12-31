"""Descriptive checks after the prespecified scale comparisons.

CSV inputs suffice. All fields in each row use the same set of graphs.
The six-method envelope and cross-time comparisons are retrospective.
"""

from collections import defaultdict
from pathlib import Path
import argparse, csv, io
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .audit import (
    Source,
    pinned_inputs,
    matchings,
    generate,
    check,
    METHODS,
    GENERAL,
    SPECIAL,
)


def graph_info(src):
    base = pinned_inputs(src)
    permutations = matchings(src, base)
    result = {}
    for x in src.rows("scale_graphs"):
        n = int(x["vertices"])
        name = x["instance"]
        info = dict(
            source=x["source"],
            copies=int(x["copies"]),
            name=name,
            n=n,
            m=int(x["edges"]),
            dev=int(x["development"]),
            negative=int(x["negative"]),
        )
        if x["source"] == "lift":
            edges, _ = generate(x, None, base, permutations)
            a = coo_matrix((edges[2], (edges[0], edges[1])), shape=(n, n))
            cc, labels = connected_components(a, directed=False)
            _, opt, w = base[x["template"]]
            q = np.asarray(list(w.values()))
            error = min(np.sum(np.abs(1 - q * alpha)) for alpha in (1.0, 0.5))
            info.update(
                components=int(cc),
                largest=int(np.bincount(labels).max()),
                bipartite_base=int(opt == len(w)),
                selection_bound_pp=100 * error / len(w),
            )
        result[name] = info
    return result


def summarize(source):
    graphs = graph_info(source)
    trials = defaultdict(dict)
    runs = {}
    for row in source.rows("scale_runs"):
        g = row["instance"]
        s = int(row["seed"])
        runs[g, s, row["method"]] = row
    # Each level letter describes the graph set, not a solver configuration.
    for row in source.rows("scale_points"):
        g = row["instance"]
        key = (g, int(row["seed"]), row["clock"], int(row["cap_ms"]))
        trials[key][row["method"]] = int(row["satisfied"])
        trials[key]["start"] = int(row["initial"]) + graphs[g]["negative"]
        if row["repeated_optimum"]:
            trials[key]["repeat"] = int(row["repeated_optimum"])
    by = defaultdict(list)
    for (g, s, clock, cap), v in trials.items():
        x = graphs[g]
        k = x["copies"]
        groups = ["all"]
        if x["source"] == "lift":
            if x["components"] == 1:
                groups.append("connected")
            if not x["bipartite_base"]:
                groups.append("nonbipartite_base")
            if x["selection_bound_pp"] == 0:
                groups.append("zero_selection_bound")
        else:
            if not x["dev"]:
                groups.append("outside_pilot")
            groups.append("under_5000" if x["n"] < 5000 else "at_least_5000")
            groups.append("signed" if x["negative"] else "positive")
        v["m"] = x["m"]
        v["general"] = max(v[a] for a in GENERAL)
        v["special"] = max(v[a] for a in SPECIAL)
        v["six"] = max(v["special"], v["general"])
        v["general_solver_2s"] = max(trials[g, s, "solver", 2000][a] for a in GENERAL)
        v["external"] = int(runs[g, s, "scip"]["exit_status"] == "EXTERNAL_STOP")
        v["guard_oracle"] = v["m"] if v["external"] else v["general"]
        v["core"] = int(runs[g, s, "heat"]["core"])
        v["template"] = g
        for which in groups:
            by[x["source"], k, which, clock, cap].append(v)
    for (panel, k, which, clock, cap), data in sorted(by.items()):
        n = len({r["template"] for r in data})
        check(n * 3 == len(data), "replicates")

        def col(q):
            return np.asarray([x[q] for x in data])

        denom = col("m")

        def avg(v):
            return float(100 * np.mean(v / denom))

        a = col("heat")
        row = dict(
            source=panel,
            copies=k,
            group=which,
            clock=clock,
            cap_ms=cap,
            graphs=n,
            trials=len(data),
            external_stops=sum(int(v["external"]) for v in data),
        )
        methods = METHODS + [
            "start",
            "heat_sample",
            "metro_sample",
            "general",
            "special",
            "guard_oracle",
            "six",
            "general_solver_2s",
        ]
        for q in methods:
            row[q] = avg(col(q))
        for q in [
            "general",
            "special",
            "metro",
            "heat_sample",
            "guard_oracle",
            "six",
            "general_solver_2s",
        ]:
            diff = a - col(q)
            row["delta_" + q] = avg(diff)
            for label, which in (
                ("wins", diff > 0),
                ("ties", diff == 0),
                ("losses", diff < 0),
            ):
                row[label + "_" + q] = int(np.sum(which))
        row["repeat"] = row["delta_general_floor"] = row["delta_special_floor"] = ""
        if panel == "lift":
            b = col("repeat")
            row["repeat"] = avg(b)
            for q in ("general", "special"):
                row["delta_" + q + "_floor"] = avg(
                    np.maximum(b, a) - np.maximum(b, col(q))
                )
        yield row


def write_or_verify(path, rows):
    stream = io.StringIO()
    w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    text = stream.getvalue().encode("utf-8")
    if path.exists():
        check(path.read_bytes() == text, "different sensitivity table")
    else:
        with path.open("xb") as f:
            f.write(text)
    print(path.name, len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    src = Source(args.evidence)
    stats = list(graph_info(src).values())
    write_or_verify(
        args.out / "scale_connectivity.csv", [x for x in stats if x["source"] == "lift"]
    )
    write_or_verify(args.out / "scale_sensitivity.csv", list(summarize(src)))
