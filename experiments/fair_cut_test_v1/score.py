from collections import Counter, defaultdict
import numpy as np
from experiments.cut_readout_v1.report import compare, holm
from .data import OUT, graphs, targets, R_SHA
from .run import STEPS, SEEDS, key, root, dest, load, digest, require, direct, sealed
from copy import deepcopy

PAIRS = [
    ("age", "base"),
    ("age_metro", "metro"),
    ("age", "single"),
    ("age_small", "base_small"),
    ("age", "color"),
]


def check(n, data):
    f = load(root(n) / "frozen.json")
    require(f["key"] == key(n) and set(f["hashes"]) == set(data), "cohort")
    for name in data:
        require(f["hashes"][name] == digest(dest(n, name)), "file " + name)


def stats(n, data, refs):
    diag = defaultdict(Counter)
    rows = []
    sums = defaultdict(list)
    ratios = defaultdict(list)
    for name, a in data.items():
        d = load(dest(n, name))
        require(
            d["key"] == key(n)
            and d["name"] == name
            and [v["s"] for v in d["rows"]] == list(SEEDS),
            "row",
        )
        cuts = defaultdict(list)
        neg = int(-a.data[a.data < 0].sum() // 2)
        total = int(np.abs(a.data).sum() // 2)
        ref = refs[name]
        for row in d["rows"]:
            for k, v in row["stats"].items():
                diag[k].update(v)
            for k, v in row["data"].items():
                z = direct(a, v)
                require(-neg <= z <= total - neg, "range")
                cuts[k].append(z)
        for k, v in cuts.items():
            sums[k].append((np.asarray(v) + neg) / total)
            ratios[k].append(np.asarray(v) / ref)
        rows.append(dict(id=name, n=a.shape[0], weight=total, negative=neg, cuts=cuts))
    scores = {k: np.asarray(v) for k, v in sums.items()}
    require(all(v.shape == (178, 5) for v in scores.values()), "coverage")
    ising = np.array([r["id"].startswith(("ising", "t2g", "t3g")) for r in rows])
    require(ising.sum() == 48, "type")
    tests = {x + "-" + y: compare(rows, scores, x, y) for x, y in PAIRS}
    holm(list(tests.values()))
    output = {}
    for k, z in scores.items():
        y = np.asarray(ratios[k])
        output[k] = dict(
            mean=float(z.mean()),
            rudy=float(z[~ising].mean()),
            ising=float(z[ising].mean()),
            reference_ratio=float(y.mean()),
            matches=int((y == 1).sum()),
            higher=int((y > 1).sum()),
        )
    per = sealed(root(n) / "per_graph.json", rows)
    return dict(
        version=key(n),
        sha=digest(root(n) / "frozen.json"),
        per_graph=per,
        graphs=len(rows),
        runs=len(rows) * len(SEEDS),
        rates=output,
        tests=tests,
        stats=diag,
    )


def report():
    data = graphs()
    for n in STEPS:
        check(n, data)
    refs = targets(data)
    groups = {str(n): stats(n, data, refs) for n in STEPS}
    family = [v for g in groups.values() for v in g["tests"].values()]
    joint = deepcopy(family)
    holm(joint)
    for x, y in zip(family, joint, strict=True):
        x["holm10"] = y["holm"]
    print("REPORT", sealed(OUT / "report.json", dict(groups=groups, table=R_SHA)))
    for n, g in groups.items():
        print(
            n,
            {
                k: (
                    round(v["mean"] * 100, 3),
                    round(v["reference_ratio"] * 100, 2),
                    v["higher"],
                )
                for k, v in g["rates"].items()
            },
        )
        for k, t in g["tests"].items():
            print(
                k,
                round(t["delta"] * 100, 4),
                np.round(np.asarray(t["ci95"]) * 100, 4),
                round(t["holm10"], 5),
            )
