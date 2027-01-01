"""Precommit graph selection, port wiring, checkpoints, and input token streams."""

import itertools
import random
from pathlib import Path

from experiments.chain_test_v1 import design as original
from experiments.chain_test_v1.design import (
    CELLS,
    digest,
    load,
    panel,
    require,
    sealed,
    value_digest,
    worker_lock,
)
from experiments.meaning_factor_v1 import design as factor
from experiments.meaning_route_v1.design import obstruction, random_key

ID = "E005-1.159"
ROOT = panel.b.BASE / "results/E005-1.159_repeat"
LOCK = ROOT / "manifest.json"
GRAPHS = ROOT / "graphs.json"
W = ("fresh", "sft")
PARTS = tuple(t + str(p) for t in W for p in (0, 1))
SEEDS = tuple(range(259301, 259317))
TESTS = ("sft", "raw", "sample", "direct4", "late", "adaptive")
PER_CELL = 48
N = len(CELLS) * PER_CELL
SOURCE = "baa0b8e1b62dabcaf41e8602afea880ad1c24ffc35f6ea49c6ffc38c46e244ae"
WORDS = "9692cf7bbaf30bd1278c45eefda12d9706cd594710b7b910cf3afe888f059a8d"


def history():
    admit = original.sparse_screen(original.screen())
    other = factor.ROOT / "graphs.json"
    require(digest(other) == SOURCE, "second sample")
    for past in (factor.prev.source(), load(other)):
        require(len(past) == 576, "earlier sample size")
        for g in past.values():
            require(admit(g["n"], g["edges"]), "history collision")
    return admit


def draw(cell, j):
    n, d, w = cell
    rng = random.Random(random_key(ID, "holdout", n, d, w, j))
    pairs = list(itertools.combinations(range(n), 2))
    edges = sorted(rng.sample(pairs, n if not d else 5 * n // 3))
    return dict(n=n, density=d, wording=w, index=j, edges=[list(e) for e in edges])


def wire(key, g):
    rng = random.Random(random_key(ID, "ports", key))
    m = len(g["edges"])
    for _ in range(500):
        mixed = set(rng.sample(range(m), 2 * (m // 4) + 1))
        cycle = obstruction(g, mixed)
        if cycle:
            return dict(g, mixed=sorted(mixed), cycle=cycle)
    raise ValueError("no conflicting cycle in " + key)


def select(admit):
    gs = {}
    for cell in CELLS:
        count = 0
        for j in range(1000):
            g = draw(cell, j)
            if not admit(g["n"], g["edges"]):
                continue
            k = "p%04d" % len(gs)
            gs[k] = wire(k, g)
            count += 1
            if count == PER_CELL:
                break
        require(count == PER_CELL, "cell coverage")
    return gs


def cases(gs):
    require(len(gs) == N, "panel size")
    rows = []
    for i, (k, g) in enumerate(sorted(gs.items())):
        require(k == "p%04d" % i, "graph key")
        raw = draw(CELLS[i // PER_CELL], g["index"])
        require(g == wire(k, raw), "redraw")
        # The writer sees only the ordinary cut. Port types never enter this input.
        row = original.question(k, raw)
        require("for side labels." in row["question"], "question schema")
        rows.append(row)
    require(len({r["question"] for r in rows}) == N, "duplicate text")
    return rows


def config():
    return dict(
        experiment=ID,
        parent=original.constants()["version"],
        earlier=[factor.prev.GRAPH_SHA, SOURCE],
        rules=WORDS,
        seeds=list(SEEDS),
        tests=list(TESTS),
        simulation=159,
        inference_seed=17,
        batch=16,
        n=N,
        per_cell=PER_CELL,
        writers={k: original.WRITERS[k] for k in W},
        code={
            s: digest(Path(__file__).with_name(s))
            for s in ("design.py", "decode.py", "run.sh")
        },
    )


def inputs():
    h = load(LOCK)
    require(h["config"] == config() and h["graphs"] == digest(GRAPHS), "input lock")
    gs = load(GRAPHS)
    cs = cases(gs)
    require(value_digest(cs) == h["cases"] and len(h["lengths"]) == N, "questions")
    return h, gs, cs


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(ROOT / "prepare.lock"):
        if LOCK.exists():
            inputs()
            print("LOCKED", digest(LOCK))
            return
        gs = select(history())
        cs = cases(gs)
        print("DISJOINT", len(gs), flush=True)
        paths = {original.model(t)[0] for t in W}
        require(len(paths) == 1, "single backbone")
        tok = AutoTokenizer.from_pretrained(paths.pop(), local_files_only=True)
        xs = [panel.preflight.encode(tok, c) for c in cs]
        meta = dict(
            config=config(),
            graphs=sealed(GRAPHS, gs),
            cases=value_digest(cs),
            lengths=list(map(len, xs)),
            encoded=[value_digest(xs[p::2]) for p in (0, 1)],
        )
        print("SEALED", sealed(LOCK, meta), digest(GRAPHS), max(meta["lengths"]))
        inputs()


if __name__ == "__main__":
    prepare()
