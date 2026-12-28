"""Verify the official MSRC_21 archive. Read the graph indicator and adjacency only."""

from collections import defaultdict
from zipfile import ZipFile

import numpy as np
from experiments.confirm_v1.assets import BASE, digest, fetch
from qihc.generic.bounded import validate

URL = "https://www.chrsmrrs.com/graphkerneldatasets/MSRC_21.zip"
SHA = "962d1633bb884acc2ff2ab0796effb40a6871753f751a5436b76410ed2b80339"
DATA = BASE / "data/cover-msrc-v1/MSRC_21.zip"
OUT = BASE / "results/E005-1.68_msrc"


def prepare():
    fetch(DATA, [URL], SHA)
    print("graphs", len(cases()), "source", digest(DATA))


def cases():
    if digest(DATA) != SHA:
        raise ValueError("MSRC_21 archive changed")
    with ZipFile(DATA) as z:
        labels = list(
            map(int, z.read("MSRC_21/MSRC_21_graph_indicator.txt").splitlines())
        )
        raw = z.read("MSRC_21/MSRC_21_A.txt").splitlines()
    verts = defaultdict(list)
    for i, k in enumerate(labels, 1):
        verts[k].append(i)
    assert sorted(verts) == list(range(1, 564)) and len(labels) == 43644
    idx = {u: i for vs in verts.values() for i, u in enumerate(vs)}
    arcs = defaultdict(set)
    for line in raw:
        a, b = map(int, line.split(b","))
        if (
            not 1 <= a <= len(labels)
            or not 1 <= b <= len(labels)
            or labels[a - 1] != labels[b - 1]
            or a == b
        ):
            raise ValueError("bad edge")
        arcs[labels[a - 1]].add((idx[a], idx[b]))
    out = []
    for key in sorted(verts):
        edges = sorted((a, b) for a, b in arcs[key] if a < b)
        if (
            not edges
            or len(arcs[key]) != 2 * len(edges)
            or any((b, a) not in arcs[key] for a, b in edges)
        ):
            raise ValueError("undirected graph expected")
        out.append(dict(id=f"msrc_{key:03}", n=len(verts[key]), edges=edges))
    assert sum(len(c["edges"]) for c in out) == 111656
    return out


def model(c):
    n = c["n"]
    rows = []
    for i, (u, v) in enumerate(c["edges"]):
        a = [0] * n
        a[u] = a[v] = 1
        rows.append(dict(id="e" + str(i), a=a, op="ge", rhs=1))
    return validate(
        dict(
            schema="bounded-integer-v2",
            variables=[dict(name="x" + str(i), lower=0, upper=1) for i in range(n)],
            objective=dict(sense="min", linear=[1] * n, quadratic=[]),
            constraints=rows,
            logic=[],
        )
    )


def adjacency(c):
    a = np.zeros((c["n"], c["n"]), dtype=np.int32)
    i, j = np.array(c["edges"]).T
    a[i, j] = a[j, i] = 1
    return a
