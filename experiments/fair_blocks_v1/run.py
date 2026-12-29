"""Compare matched slot counts separately from the full age-priority guarantee."""

from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from experiments.cut_readout_v1.data import graph, BASE, SEEDS, INDEX
from experiments.cut_readout_v1.kernel import masks, draw, serial
from experiments.cut_readout_v1.run import root, path, serialize, direct, warm, binding
from experiments.cut_readout_v1.report import compare, holm
from experiments.blind_transfer_v1.replay import sealed
from experiments.contract_feedback_v1.archive import require
from qihc.experiment_runtime.storage import load, digest, worker_lock
from .schedule import age, trim, summary

OUT = BASE / "results/E005-1.82_fair"
PIN = "695dcba4e5cc60d3db5e546f8d3dc60cd6bd777c8e3eea50eb7881d7e360ee5c"
PAIRS = [
    ("age", "base"),
    ("age_metro", "metro"),
    ("age", "single"),
    ("age_small", "base_small"),
]


def key():
    require(digest(root(80) / "per_graph.json") == PIN, "scores")
    z = load(root(80) / "frozen.json")
    require(z["binding"] == binding(80), "old predictions")
    info = dict(
        parent=PIN,
        program={
            f: digest(Path(__file__).with_name(f)) for f in ["schedule.py", "run.py"]
        },
        dependencies=z["binding"]["source"],
    )
    return info, z["hashes"]


def dest(name):
    return OUT / "graphs" / (name + ".json")


def one(item):
    name, b, hashes = item
    p = dest(name)
    if p.exists():
        require(load(p)["key"] == b, "cache")
        return digest(p)
    a = graph(name)
    rows = []
    for s in SEEDS:
        f = path(80, name, s)
        require(digest(f) == hashes[f.name], "parent")
        old = load(f)["data"]
        regular = masks(a, name, s)
        order = age(a.indptr, a.indices, a.shape[0], name, s)
        left, right = trim(order, regular, name, s)
        out = {}
        for label, blocks in [
            ("base", regular),
            ("age", order),
            ("base_small", right),
            ("age_small", left),
            ("metro", regular),
            ("age_metro", order),
        ]:
            kernel = "metro" if "metro" in label else "heat"
            y, x, _, _ = draw(a, name, s, blocks, kernel, True)
            out[label] = serialize(y)
            if label == "age":
                out["sample"] = serialize(x)
            if label in ("base", "metro"):
                require(serialize(y) == old[kernel], "prior parity")
        out["single"] = serialize(serial(a, name, s, sum(map(len, order)), True))
        diag = {
            k: summary(a, bl)
            for k, bl in (
                ("base", regular),
                ("age", order),
                ("base_small", right),
                ("age_small", left),
            )
        }
        require(
            diag["age"]["low"] == 0
            and diag["base_small"]["draws"] == diag["age_small"]["draws"],
            "budget",
        )
        rows.append(dict(s=s, out=out, stats=diag))
    return sealed(p, dict(key=b, name=name, rows=rows))


def run():
    b, h = key()
    names = sorted(INDEX, key=lambda k: -INDEX[k][1])
    warm()
    with ProcessPoolExecutor(6, initializer=warm) as pool:
        values = dict(
            zip(names, pool.map(one, [(name, b, h) for name in names]), strict=True)
        )
    print(
        "FROZEN", len(values), sealed(OUT / "frozen.json", dict(key=b, values=values))
    )


def report():
    f = OUT / "frozen.json"
    hist = load(f)
    b, _ = key()
    require(hist["key"] == b and set(hist["values"]) == set(INDEX), "freeze")
    groups = defaultdict(list)
    stats = defaultdict(Counter)
    rows = []
    for name in INDEX:
        a = graph(name)
        neg = int((a.data < 0).sum() // 2)
        p = dest(name)
        require(digest(p) == hist["values"][name], "graph")
        d = load(p)
        require(
            d["name"] == name and [r["s"] for r in d["rows"]] == list(SEEDS),
            "alignment",
        )
        vals = defaultdict(list)
        for r in d["rows"]:
            for k, z in r["out"].items():
                vals[k].append(direct(a, z))
            for k, z in r["stats"].items():
                stats[k].update(z)
        for k, cuts in vals.items():
            groups[k].append((np.array(cuts) + neg) / (a.nnz // 2))
        rows.append(dict(id=name, negative=neg, edges=a.nnz // 2, cuts=vals))
    signed = np.array([r["negative"] > 0 for r in rows])
    scores = {k: np.asarray(v) for k, v in groups.items()}
    labels = {
        k: dict(
            mean=float(z.mean()),
            signed=float(z[signed].mean()),
            positive=float(z[~signed].mean()),
        )
        for k, z in scores.items()
    }
    tests = {x + "-" + y: compare(rows, scores, x, y) for x, y in PAIRS}
    holm(list(tests.values()))
    require(
        stats["base"]["unseen"] == 10091 and stats["base"]["low"] == 4077, "baseline"
    )
    per = sealed(OUT / "per_graph.json", rows)
    obj = dict(
        sha=digest(f),
        per_graph=per,
        key=b,
        means=labels,
        tests=tests,
        diagnostics=stats,
        n=len(rows),
    )
    print("REPORT", sealed(OUT / "report.json", obj))
    print({k: round(v["mean"] * 100, 4) for k, v in labels.items()})
    print(
        "unvisited",
        stats["age"]["unseen"],
        "draws",
        stats["base"]["draws"],
        stats["age"]["draws"],
    )
    for k, v in tests.items():
        print(
            k,
            round(100 * v["delta"], 3),
            np.round(np.asarray(v["ci95"]) * 100, 4),
            round(v["holm"], 5),
        )


if __name__ == "__main__":
    with worker_lock(OUT / "run.lock"):
        {"run": run, "report": report}[sys.argv[1]]()
