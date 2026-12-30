"""Derive a label-free workload. The supplied edge lists suffice to rerun it."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import numpy as np
from experiments.scale_cut_v1.engines import need, verify_edges
from experiments.scale_cut_v1.study import public
from qihc.experiment_runtime.storage import digest, load

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "templates.json"
GSET = HERE.parent / "cut_readout_v1" / "gset.json"
GRAPH_SHA = "932337ae428e9cf19543a43b940b78c29e57c6f9cadf2cb320d34950bf9ea574"
DRAFT_SHA = "3d4e558f2f4f6f19cfb38c6cb0cb85a7a836ac7276f4b1bbd8daa88d43f068a5"
TEMPLATES_SHA = "cd522a0c0cd019e8ecc2bc01f494824596df1319e88b8ba94316b23b44f2fded"
SIZES = (1, 16, 128, 512)


def derive(folder):
    def table(name, sha):
        p = folder / ("prospective_" + name + ".csv")
        need(digest(p) == sha, name)
        with p.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    truth = table("graphs", GRAPH_SHA)
    drafts = [r for r in table("programs", DRAFT_SHA) if r["writer"] == "continued"]
    models = {r["graph"]: json.loads(r["program"]) for r in drafts}
    need(
        len(truth) == len(drafts) == len(models) == 72
        and {r["graph"] for r in truth} == set(models),
        "coverage",
    )
    items = {}
    for r in truth:
        gid = r["graph"]
        n = int(r["n"])
        p = models[gid]
        need(len(p["variables"]) == n and not p["constraints"], "cut contract")
        obj = p["objective"]
        sign = {"max": -1, "min": 1}[obj["sense"]]
        weights = Counter()
        for i, j, q in obj["quadratic"]:
            need(i != j and q == int(q), "interaction")
            weights[tuple(sorted((int(i), int(j))))] += sign * int(q)
        edges = json.loads(r["question"].splitlines()[-1])["undirected edges"]
        need(
            set(weights) == set(map(tuple, edges)) and len(weights) == len(edges),
            "support",
        )
        need(all(q in (2, 4) for q in weights.values()), "retained signs and scale")
        items[gid] = dict(
            n=n, edges=[[i, j, q // 2] for (i, j), q in sorted(weights.items())]
        )
    return dict(sorted(items.items()))


def wire(template, factor, i, j):
    # No solver seed, solution, or search time enters a wiring.
    r = random.Random(
        int.from_bytes(
            hashlib.sha256(f"E005-1.136|{template}|{factor}|{i}|{j}".encode()).digest(),
            "little",
        )
    )
    p = list(range(factor))
    r.shuffle(p)
    return p


def lift(template, base, k):
    need(k >= 1, "lift")
    e = np.empty((len(base["edges"]), k, 3), np.int32)
    idx = np.arange(k)
    for p, (i, j, w) in enumerate(base["edges"]):
        e[p, :, 0] = i * k + idx
        e[p, :, 1] = j * k + np.asarray(wire(template, k, i, j))
        e[p, :, 2] = w
    return base["n"] * k, e.reshape(-1, 3)


def collection(study):
    if study == "lift":
        need(digest(SOURCE) == TEMPLATES_SHA, "template version")
        return load(SOURCE)
    need(study == "gset", "collection")
    return load(GSET)


def make(study, items, name, k):
    if study == "lift":
        n, e = lift(name, items[name], k)
    else:
        need(k == 1, "public")
        n, e = public(name)
        need(
            [n, len(e)] == items[name][1:] and np.all(np.abs(e[:, 2]) == 1),
            "Gset statistics",
        )
    verify_edges(n, e)
    return n, e


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="E005-1.134 evidence CSV folder")
    p.add_argument("target", type=Path, help="file to verify, or a new path")
    a = p.parse_args()
    data = derive(a.source)
    b = (
        "{\n"
        + ",\n".join(
            json.dumps(t) + ":" + json.dumps(row, separators=(",", ":"))
            for t, row in data.items()
        )
        + "\n}\n"
    ).encode()
    if a.target.exists():
        need(a.target.read_bytes() == b, "existing artifact differs")
    else:
        with a.target.open("xb") as f:
            f.write(b)
    print(len(data), digest(a.target))
