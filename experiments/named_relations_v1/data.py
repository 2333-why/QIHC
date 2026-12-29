"""Pin only the public zero-shot JSON. No Python objects from the archive are loaded."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib, urllib.request, zlib
import networkx as nx
from experiments.blind_transfer_v1.cohort import graph_model, add_history, prior, exact
from experiments.blind_transfer_v1 import common as baseline
from experiments.blind_transfer_v1.replay import sealed
from .common import (
    OUT,
    MAN,
    BASE,
    COUNT,
    PARENT,
    code,
    relation,
    inputs,
    digest,
    load,
    require,
    worker_lock,
)

URL = "https://drive.usercontent.google.com/download?id=1NjULkBbM3kS15Q_1YVcPmTQ-DWiNJM9r&export=download&confirm=t"
ZIP_BYTES = "d3644b91462aa7a17dee5e0fc48a5cea3ca5d255e94753d3777273a3fe87b946"
DATA = "7d316f3ad8e87048e7b6fd7d1a937cf47ff7f82aceea039bed2c40648a73f7a9"
FILE = BASE / "data/arena-v1/0shot.json"


def obtain():
    if not FILE.exists():
        start, size = 1315910352, 2488154
        part = f"bytes={start}-{start+size-1}"
        req = urllib.request.Request(URL, headers={"Range": part})
        with urllib.request.urlopen(req, timeout=90) as resp:
            require(resp.status == 206, "range response required")
            raw = resp.read(size + 1)
        require(hashlib.sha256(raw).hexdigest() == ZIP_BYTES, "compressed range")
        body = zlib.decompress(raw, -15)
        require(
            len(body) == 19939168 and hashlib.sha256(body).hexdigest() == DATA,
            "zero-shot asset",
        )
        FILE.parent.mkdir(parents=True, exist_ok=True)
        with FILE.open("xb") as f:
            f.write(body)
    require(digest(FILE) == DATA, "data revision")
    return load(FILE)


def shape(q):
    """Independent name-pair expansion by dictionary lookup, without splitting on 'and'."""
    lines = q.splitlines()
    names = lines[4][lines[4].index(":") + 2 :].removesuffix(".").split(", ")
    g = nx.Graph()
    g.add_nodes_from(names)
    lookup = {a + " and " + b: (a, b) for a in names for b in names if a != b}
    for p in lines[5].partition(": ")[2].removesuffix(".").split(", "):
        g.add_edge(*lookup[p])
    n, pairs, _ = relation(q)
    recovered = {tuple(sorted([names.index(i), names.index(j)])) for i, j in g.edges}
    require(n == len(g) and pairs == recovered, "edge recovery")
    return g


def check(c):
    t = c["family"]
    n, p, e = relation(c["question"])
    m = graph_model(
        "MIS" if t == "MCP" else t, n, dict(pairs=sorted(e if t == "MCP" else p))
    )
    answer = exact(m)
    g = shape(c["question"])
    size = max(map(len, nx.find_cliques(g if t == "MCP" else nx.complement(g))))
    require(
        answer["optimum"] == (n - size if t == "MVC" else size),
        "two optimum calculations",
    )
    return answer


def collides(seen, n, edges):
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(edges)
    group = seen.g[tuple(sorted(dict(g.degree()).values()))]
    return any(nx.is_isomorphic(g, h) for h in group)


def select(data, seen):
    cs, idx = [], []
    rejected = Counter()
    for t, limit in COUNT.items():
        pool = data[t]["hard"]
        require(len(pool) == 500, "source size")
        order = sorted(
            range(len(pool)),
            key=lambda i: hashlib.sha256(
                f"arena-20261229-{t}-{i}".encode()
            ).hexdigest(),
        )
        count = 0
        for i in order:
            text = pool[i]
            try:
                n, edges, other = relation(text)
            except ValueError as e:
                rejected[str(e)] += 1
                continue
            if not 15 <= n <= 30:
                rejected["size"] += 1
                continue
            if any(collides(seen, n, z) for z in (edges, other)):
                rejected["isomorphic"] += 1
                continue
            for z in (edges, other):
                seen.insert(n, dict(pairs=sorted(z)))
            lines = text.splitlines()
            require(
                len(lines) == 7 and lines[6].startswith("Identify "), "prompt format"
            )
            last = f"In the order of the names in the list, use one binary variable per person, x0 through x{n-1}. A value of 1 means included in the selected subset."
            q = "\n".join([*lines[:6], last])
            cid = f"r{len(cs):03d}"
            c = dict(
                id=cid,
                dataset="arena",
                question=q,
                family=t,
                variable_names=[f"x{j}" for j in range(n)],
            )
            cs.append(c)
            idx.append(
                dict(
                    id=cid,
                    family=t,
                    source=i,
                    n=n,
                    edges=len(edges),
                    text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                )
            )
            count += 1
            if count == limit:
                break
        require(count == limit, "incomplete stratum")
    return cs, idx, dict(rejected)


def prepare():
    with worker_lock(OUT / "prepare.lock"):
        if MAN.is_file():
            h, cs = inputs()
            require(
                h["references"] == digest(OUT / "references.json")
                and h["index"] == digest(OUT / "index.json"),
                "references",
            )
            print("VERIFIED", len(cs), digest(MAN))
            return
        data = obtain()
        require(digest(baseline.MAN) == PARENT, "parent")
        _, cs = baseline.inputs()
        root = baseline.OLD
        require(digest(root / "manifest.json") == baseline.PARENT, "history")
        require(
            digest(root / "cases.json") == load(root / "manifest.json")["cases"],
            "cases",
        )
        seen = prior()
        add_history(seen, load(root / "cases.json") + cs)
        rows, index, skip = select(data, seen)
        print("SELECTED", len(rows), skip, flush=True)
        with ProcessPoolExecutor(6) as pool:
            refs = dict(
                zip(
                    [r["id"] for r in rows],
                    pool.map(check, rows, chunksize=4),
                    strict=True,
                )
            )
        h = dict(
            cases=sealed(OUT / "cases.json", rows),
            index=sealed(OUT / "index.json", index),
            references=sealed(OUT / "references.json", refs),
            rejected=skip,
            code=code("common", "data"),
            release=DATA,
            scope=COUNT,
            parent=PARENT,
        )
        print("PREPARED", len(refs), sealed(MAN, h), flush=True)


if __name__ == "__main__":
    prepare()
