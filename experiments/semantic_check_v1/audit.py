"""Post-scoring verification for E005-1.125 and E005-1.127.

No model, solver, fitting or evaluation modules are imported. Arrays are
indexed by the bit mask of a complete assignment, with x0 in the low bit.
The default mode reads the frozen search archives as well as the graphs.
"""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import zlib

import numpy as np


LOCKS = {
    125: (
        "E005-1.125_graphs",
        "98d4fcd2a26107eb982a42833cd37d60f275353134c150edc8abab9d38e31639",
        ("MIS", "MVC", "MDS", "MAXCUT"),
        "traces",
    ),
    127: (
        "E005-1.127_semantic",
        "839d38b9a5092f6c592b5d5c6ce8cf91426b739fe2bbe51e9278f6f1bc90dd81",
        ("MVC", "MDS"),
        "decisions",
    ),
}


def require(ok, key):
    if not ok:
        raise ValueError(f"verification failed for {key}")


def read(path, digest):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, path.name)
    return json.loads(data)


def enumerate_graph(n, edges):
    """Return Hamming sizes, independent masks, dominating masks and cut sizes."""
    require(1 <= n <= 24, "size")
    neighbors = [0] * n
    for u, v in edges:
        require(0 <= u < v < n and not neighbors[u] & (1 << v), "simple graph")
        neighbors[u] |= 1 << v
        neighbors[v] |= 1 << u
    size = np.zeros(1 << n, dtype=np.uint8)
    adjacent = np.zeros(1 << n, dtype=np.uint32)
    cuts = np.zeros(1 << n, dtype=np.int16)
    for i, mask in enumerate(neighbors):
        # Add i to each subset of {0,...,i-1}. Only edges incident to i change.
        k = 1 << i
        size[k : 2 * k] = size[:k] + 1
        adjacent[k : 2 * k] = adjacent[:k] | mask
        idx = np.arange(k, dtype=np.uint32)
        cuts[k : 2 * k] = cuts[:k] + mask.bit_count() - 2 * size[idx & mask]
    idx = np.arange(1 << n, dtype=np.uint32)
    return size, (idx & adjacent) == 0, (idx | adjacent) == len(size) - 1, cuts


def labels(table, family):
    size, independent, dominated, cuts = table
    if family == "MAXCUT":
        return np.ones(len(size), dtype=bool), cuts, int(cuts.max())
    if family == "MIS":
        return independent, size, int(size[independent].max())
    if family == "MVC":
        # Reversing the mask order maps each subset to its complement.
        return independent[::-1], size, int(size[independent[::-1]].min())
    require(family == "MDS", family)
    return dominated, size, int(size[dominated].min())


def pool(encoded, n):
    raw = zlib.decompress(base64.b64decode(encoded, validate=True))
    codes = np.frombuffer(raw, dtype="<u4")
    require(len(codes) in (2048, 2640) and int(codes.max()) < n, "archive")
    return codes


def verify_path(study, row, data, feasible, optimal):
    """Check full indicators, including empty attempts and free reranking."""
    if study == 125:
        trace = data["content"]["trace"]
        require(
            set(trace["choices"]) == {"raw", "raw_local", "full", "local"}, "125 arms"
        )
    else:
        trace = data["data"]
        require(len(trace["seeds"]) == (3 if row["valid"] else 0), "127 seeds")
        require(
            set(row["arms"]) == {"structural", "direct", "witness", "late"}, "127 arms"
        )
    archives = {k: pool(z, len(feasible)) for k, z in trace["pools"].items()}
    positions = present = 0
    for a, results in row["arms"].items():
        for j in range(3):
            positions += 1
            if study == 125:
                choice = trace["choices"][a][j]
                picks = {k: results[k][j] for k in ("online", "draft", "corrected")}
                expected = results["oracle"][j], row["feasible"][a][j]
                require(row["hits"][a][j] == picks["online"], "online")
                primary = "online"
            else:
                choice = trace["seeds"][j][a] if row["valid"] else None
                picks = {"answer": results["hits"][j]}
                expected = results["covered"][j], results["feasible"][j]
                require(
                    results["decision"][j] == (choice and choice["answer"]),
                    "recorded decision",
                )
                primary = "answer"
            require(bool(choice) == bool(row["valid"]), "parse status")
            if choice is None:
                require(expected == (0, 0) and not any(picks.values()), "empty attempt")
                continue
            codes = archives[choice["pool"]]
            seen = int(optimal[codes].any())
            present += seen
            for k, value in picks.items():
                x = choice[k]
                require(x in codes and int(optimal[x]) == value, (row["id"], a, j, k))
            require(
                (seen, int(feasible[choice[primary]])) == expected, "seen and feasible"
            )
            if study == 125:
                require(len(codes) == results["size"][j], "size")
                require(
                    len(np.unique(codes)) == results["unique"][j], "distinct states"
                )
    return positions, present


def audit(k, base, references):
    name, digest, tasks, folder = LOCKS[k]
    directory = base / "results" / name
    m = read(directory / "manifest.json", digest)
    graphs = read(directory / "graphs.json", m["graphs"])
    cases = read(directory / "cases.json", m["cases"])
    refs = read(directory / "references.json", m["refs"])
    require(
        len(graphs) == 72 and len(cases) == len(refs) == 72 * len(tasks), "population"
    )
    require(set(refs) == {c["id"] for c in cases}, "reference ids")
    if not references:
        report = json.loads((directory / "report.json").read_bytes())
        require(report["manifest"] == digest, "report")
        group = read(directory / folder / "frozen.json", report[folder])
        allrows = read(directory / "rows.json", report["rows"])
        rows = {r["id"]: r for r in allrows}
        require(
            len(allrows) == len(rows)
            and set(rows) == set(refs) == set(group["hashes"]),
            "scored ids",
        )
    totals = dict(
        study=k,
        graphs=len(graphs),
        cases=len(cases),
        subsets=0,
        tested_paths=0,
        paths_with_optimum=0,
        optimal_assignments=0,
    )
    for graph, g in sorted(graphs.items()):
        queries = [q for q in cases if q["graph"] == graph]
        require(sorted(q["family"] for q in queries) == sorted(tasks), "family block")
        table = enumerate_graph(g["n"], g["edges"])
        totals["subsets"] += 1 << g["n"]
        for c in queries:
            cid, task = c["id"], c["family"]
            require(
                json.loads(c["question"].splitlines()[-1])
                == {"undirected edges": g["edges"]},
                "graph",
            )
            valid, score, opt = labels(table, task)
            wins = valid & (score == opt)
            totals["optimal_assignments"] += int(wins.sum())
            x = refs[cid]["x"]
            require(len(x) == g["n"] and set(x) <= {0, 1}, cid)
            require(
                opt == refs[cid]["optimum"]
                and wins[sum(b << j for j, b in enumerate(x))],
                cid,
            )
            if not references:
                item = read(directory / folder / (cid + ".json"), group["hashes"][cid])
                row = rows[cid]
                require(row["family"] == task and row["graph"] == graph, "task")
                require(
                    row["optimum" if k == 125 else "objective"] == opt,
                    "recorded optimum",
                )
                count, hits = verify_path(k, row, item, valid, wins)
                totals["tested_paths"] += count
                totals["paths_with_optimum"] += hits
        del table, valid, score, wins
    if not references:
        require(totals["tested_paths"] == len(refs) * 12, "path count")
        totals["rows_sha256"] = report["rows"]
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=int, choices=tuple(LOCKS))
    parser.add_argument("--references-only", action="store_true")
    options = parser.parse_args()
    default = "/inspire/hdd/global_user/czxs25210022/why"
    result = audit(
        options.study,
        Path(os.environ.get("QIHC_BASE", default)),
        options.references_only,
    )
    print(json.dumps(result, sort_keys=True))
