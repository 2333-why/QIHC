"""Bind the pre-existing language requests and choose mixed links before scoring."""

from collections import Counter
import json
from pathlib import Path
import random
from zipfile import ZipFile

from experiments.chain_test_v1 import audit as prior
from experiments.contract_feedback_v1.report import canonical
from experiments.meaning_route_v1.design import obstruction, random_key
from experiments.meaning_words_v1 import design as words
from experiments.meaning_words_v1.design import (
    N,
    need,
    sealed,
    worker_lock,
    load,
    digest,
    value_digest,
)

ID = "E005-1.158"
ROOT = words.panel.b.BASE / "results/E005-1.158_joint"
BASE = words.panel.b.BASE / "results/E005-1.143_chain/pbit_chain.zip"
RULES = words.ROOT / "pbit_words.zip"
BASE_HASH = "df9113f73f13814bcfe5eb41baf8a3de559497f35142d3a088e32b3fa7ca459b"
RULE_LOCK = "9692cf7bbaf30bd1278c45eefda12d9706cd594710b7b910cf3afe888f059a8d"
TAGS = ("sft", "replay", "equal", "fresh", "compiler")
SEEDS = tuple(range(240301, 240317))
CONTRASTS = ("sft", "raw", "sample", "direct4", "late", "adaptive")
LOCK = ROOT / "manifest.json"
INPUTS = ROOT / "design.json"
FROZEN = ROOT / "frozen.json"
REFERENCES = ROOT / "reference.json"


def signed(prog, changed):
    """Invert selected edge parities, preserving the unary residual exactly."""
    cols, sense, b, q, rows, logic = prog
    result = list(b)
    terms = []
    for i, j, w in q:
        if (min(i, j), max(i, j)) in changed:
            result[i] += w
            result[j] += w
            w = -w
        terms.append([i, j, w])
    return (cols, sense, result, sorted(terms), rows, logic)


def programs(g, row):
    if not int(row["usable"]):
        return None
    x = canonical(json.loads(row["program"]))
    need(
        len(x[0]) == g["n"]
        and not x[4]
        and not x[5]
        and all(i < j for i, j, _ in x[3]),
        "base cut",
    )
    mask = {tuple(g["edges"][i]) for i in g["mixed"]}
    raw = signed(x, mask)
    method, corrected = prior.corrected(g["question"], x)
    other, projected = prior.corrected(g["question"], raw)
    need(
        method == row["kind"]
        and method == other
        and signed(corrected, mask) == projected,
        "commuting interventions",
    )
    return (x, raw, corrected, projected)


def marked(name, g):
    rng = random.Random(random_key(ID, name, "wiring"))
    m = len(g["edges"])
    for _ in range(500):
        mixed = set(rng.sample(range(m), 2 * (m // 4) + 1))
        certificate = obstruction(g, mixed)
        if certificate:
            return dict(g, mixed=sorted(mixed), cycle=certificate)
    raise ValueError(name)


def load_graphs(z):
    gs = {}
    cells = Counter()
    for r in prior.read(z, "graphs"):
        key = r["graph"]
        n = int(r["n"])
        edges = prior.payload_of(r["question"])["undirected edges"]
        need(
            edges == sorted(edges)
            and all(0 <= a < b < n for a, b in edges)
            and len(set(map(tuple, edges))) == int(r["edges"]),
            "simple graph",
        )
        d, w = int(r["density"]), int(r["wording"])
        cells[n, d, w] += 1
        gs[key] = marked(
            key, dict(n=n, edges=edges, density=d, wording=w, question=r["question"])
        )
    need(
        set(gs) == {"z%03d" % i for i in range(N)}
        and len(cells) == 24
        and set(cells.values()) == {24},
        "panel",
    )
    return gs


def settings():
    return dict(
        experiment=ID,
        base=BASE_HASH,
        rule_lock=RULE_LOCK,
        seed=158,
        draws=10000,
        tests=list(CONTRASTS),
        tags=list(TAGS),
        seeds=list(SEEDS),
        chains=16,
        steps=37,
        prefix=1792,
        design=digest(Path(__file__)),
    )


def prepare():
    with worker_lock(ROOT / "prepare.lock"):
        need(digest(BASE) == BASE_HASH and digest(words.LOCK) == RULE_LOCK, "upstream")
        words.inputs()
        with ZipFile(BASE) as z:
            gs = load_graphs(z)
            arr = [programs(gs[r["graph"]], r) for r in prior.read(z, "programs")]
        need(len(arr) == N * len(TAGS), "full programs")
        inputs = sealed(INPUTS, gs)
        print("PREPARED", inputs, len(gs), sum(x is not None for x in arr))
        print("LOCK", sealed(LOCK, dict(settings=settings(), panel=inputs)))


def source():
    need(
        digest(BASE) == BASE_HASH
        and load(LOCK) == dict(settings=settings(), panel=digest(INPUTS)),
        "frozen design",
    )
    gs = load(INPUTS)
    grouped = {k: {} for k in gs}
    with ZipFile(BASE) as z:
        need(load_graphs(z) == gs, "wiring")
        for r in prior.read(z, "programs"):
            g = r["graph"]
            grouped[g][r["writer"]] = programs(gs[g], r)
    need(all(tuple(v) == TAGS for v in grouped.values()), "writer order")
    return gs, grouped


if __name__ == "__main__":
    prepare()
