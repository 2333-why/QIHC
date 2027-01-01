"""Describe archived direct vectors and separate parsing and search loss exactly."""

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from qihc.experiment_runtime.storage import digest
from experiments.chain_test_v1.design import sealed, require

DIRECT = "d7e8cc6b81818a0155de57c2f05504eccc7a2fd37b63f1941671b566a09bb843"


def read(z, name):
    return list(
        csv.DictReader(io.TextIOWrapper(z.open(name + ".csv"), encoding="utf8"))
    )


def cut(x, edges):
    return sum(((x >> i) ^ (x >> j)) & 1 for i, j in edges)


def describe(factor, direct):
    require(digest(direct) == DIRECT, "fixed material")
    with ZipFile(direct) as z:
        rows = read(z, "answers")
    with ZipFile(factor) as z:
        req = {r["request"]: r for r in read(z, "requests")}
        gs = json.loads(z.read("graphs.json"))
        solutions = json.loads(z.read("optima.json"))
    require(len(gs) == len(solutions) == 576 and len(req) == 1152, "coverage")
    results = {}
    for tag, mode in (
        ("immediate", "factor2"),
        ("reason", "factor4"),
        ("base_immediate", "base_factor2"),
        ("base_reason", "base_factor4"),
    ):
        selection = [r for r in rows if r["method"] == tag]
        require(
            len(selection) == 1152 and {r["request"] for r in selection} == set(req),
            tag,
        )
        patterns = Counter()
        vector = {}
        regret = Counter()
        exact = direct_exact = predicted = tie_free = alternate = 0
        for r in selection:
            q = req[r["request"]]
            k = q["graph"]
            t, b, h = int(q["opposite"]), int(q[mode + "_bit"]), int(q["group"])
            n, edges = gs[k]["n"], gs[k]["edges"]
            y = int(r["mask"])
            best = int(q["optimum"])
            got = cut(y ^ (h * t), edges)
            require(
                0 <= y < 2**n
                and cut(h, edges) % 2 == 1
                and got == int(r["cut"]) <= best,
                "switch evaluation",
            )
            vector[k, t] = y
            patterns[n, y] += 1
            alternate += all(((y >> j) ^ (y >> (j + 1))) & 1 for j in range(n - 1))
            regret[best - got] += 1
            direct_exact += got == best
            predicted += b == t
            # Any optimal display vector works. Check every tie explicitly.
            points = [cut(x ^ (h * b) ^ (h * t), edges) for x in solutions[k]]
            require(
                bool(points) and all((v == best) == (b == t) for v in points), "ties"
            )
            exact += points[0] == best
            tie_free += len(points)
        require(exact == predicted and direct_exact == regret[0], "counts")
        results[tag] = dict(
            unique=len(patterns),
            same=sum(vector[k, 0] == vector[k, 1] for k in gs),
            alternating=alternate,
            gap={str(k): v for k, v in sorted(regret.items())},
            exact=exact,
            trials=len(selection),
            all_ties_checked=tie_free,
        )
    return dict(
        direct=digest(direct),
        factor=digest(factor),
        methods=results,
        uniform_expected=sum(
            2 * len(solutions[k]) / 2 ** g["n"] for k, g in gs.items()
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("factor", "direct", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    data = describe(a.factor, a.direct)
    print("CONTEXT", sealed(a.output, data))
