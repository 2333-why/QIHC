"""CPU preparation for the crossed test. Each graph receives just one wording."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import random
from pathlib import Path

from experiments.prospective_cuts_v1 import design as prev
from experiments.prospective_cuts_v1 import study
from experiments.prospective_cuts_v1.design import (
    digest,
    load,
    require,
    sealed,
    value_digest,
    worker_lock,
    panel,
)
from experiments.parent_replay_v1 import data as replay

OUT = panel.b.BASE / "results/E005-1.143_chain"
LOCK = OUT / "manifest.json"
PRIOR = dict(prev.PAST)
PRIOR[prev.OUT] = "7855f3dc91f5db3020e5c8dde48b50708c45d00be1432e11cbd4780fcdb322da"
WRITERS = dict(
    sft=prev.WRITERS["sft"],
    replay=replay.ADAPTER,
    equal="12a0c373d210f5d3da9bf783bfed33df21d5539ca2faa6705393a01d6f9fd191",
    fresh=panel.ADAPTER,
)
SEEDS = tuple(range(240301, 240317))
CELLS = tuple(itertools.product((15, 21, 27), range(2), range(4)))
PER_CELL = 24
N = len(CELLS) * PER_CELL
TESTS = (
    "recoverable",
    "training",
    "augmentation",
    "weights",
    "feedback",
    "control",
    "readout",
    "beyond_orders",
)
TEXT = (
    *panel.cohort.TEXT["MAXCUT"],
    panel.TEXT["MAXCUT"],
    "Give each site one of two flags. A link earns a point only when its ends "
    "carry different flags. Maximize the total points. Either flag may be "
    "used any number of times.",
)


def model(tag):
    require(tag in WRITERS, "checkpoint")
    ck = panel.preflight.lane_file(71)
    require(digest(ck) == panel.CHECK, "model descriptor")
    meta = load(ck)["binding"]
    if tag == "replay":
        weight = replay.weights("q32")
    else:
        filename, h = meta["weights"][tag]
        require(h == WRITERS[tag], "manifest adapter")
        weight = Path(filename)
    root = panel.b.CHECKPOINTS["fresh"]
    require(
        digest(weight) == WRITERS[tag]
        and panel.preflight.model_id(root) == meta["model"],
        "weight revision",
    )
    return root, weight


def screen():
    seen = panel.screen()
    for folder, expected in PRIOR.items():
        lock = folder / "manifest.json"
        data = folder / "graphs.json"
        require(
            digest(lock) == expected and digest(data) == load(lock)["graphs"],
            "previous graph files",
        )
        prior = load(data)
        require(len(prior) == 72, "previous count")
        for g in prior.values():
            require(
                panel.follow.accept(seen, g["n"], dict(pairs=g["edges"])),
                "previous duplicate",
            )
    return seen


def draw(n, degree, wording, index):
    key = f"cross-143-{n}-{degree}-{wording}-{index}"
    rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest(), 16))
    m = n if degree == 0 else 5 * n // 3
    edges = sorted(rng.sample(list(itertools.combinations(range(n), 2)), m))
    return dict(
        n=n,
        density=degree,
        wording=wording,
        index=index,
        edges=[list(e) for e in edges],
    )


def sparse_screen(seen):
    """Represent every graph and its complement by the sparser one.

    The new graphs always have fewer than half the possible edges, so
    equality up to complementation reduces to plain isomorphism here.
    """
    import networkx as nx
    from collections import defaultdict

    def signature(g):
        return tuple(
            sorted((g.degree(i), tuple(sorted(g.degree(j) for j in g[i]))) for i in g)
        )

    groups = defaultdict(list)
    for key, bucket in seen.g.items():
        n = len(key)
        if n not in (15, 21, 27):
            continue
        for g in bucket:
            m = g.number_of_edges()
            if 4 * m == n * (n - 1):
                continue
            h = nx.complement(g) if 4 * m > n * (n - 1) else g
            groups[signature(h)].append(h)

    def admit(n, edges):
        require(4 * len(edges) < n * (n - 1), "sparse representative")
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from(edges)
        bucket = groups[signature(g)]
        if any(nx.is_isomorphic(g, h) for h in bucket):
            return False
        bucket.append(g)
        return True

    return admit


def select(seen):
    accept = sparse_screen(seen)
    graphs = {}
    for n, density, w in CELLS:
        count = 0
        for j in range(1000):
            g = draw(n, density, w, j)
            if not accept(n, g["edges"]):
                continue
            graphs[f"z{len(graphs):03d}"] = g
            count += 1
            if count == PER_CELL:
                break
        require(count == PER_CELL, "cell shortfall")
    return graphs


def question(gid, g):
    w = g["wording"]
    c = panel.cohort.wrap(
        "MAXCUT", g["n"], dict(pairs=g["edges"]), "novel", w % 2, "n" + gid, gid
    )
    lines = c["question"].splitlines()
    lines[-1 if w % 2 else 0] = TEXT[w]
    c.update(variant=w, dataset="chain", graph=gid, question="\n".join(lines))
    return c


def verify(graphs, cs):
    require(len(graphs) == len(cs) == len({c["id"] for c in cs}) == N, "counts")
    require(
        Counter((g["n"], g["density"], g["wording"]) for g in graphs.values())
        == Counter(dict.fromkeys(CELLS, PER_CELL)),
        "balance",
    )
    for i, c in enumerate(cs):
        gid = f"z{i:03d}"
        g = graphs[gid]
        require(g == draw(g["n"], g["density"], g["wording"], g["index"]), "draw")
        require(c == question(gid, g) and "for side labels." in c["question"], "prompt")


def constants():
    folder = Path(__file__).parent
    identity = value_digest(
        dict(
            prior=prev.version(),
            ours={
                name: digest(folder / name)
                for name in ("design.py", "decode.py", "run.sh")
            },
            dependencies=[
                digest(Path(x.__file__)) for x in (replay, study, panel.cohort)
            ],
        )
    )
    return dict(
        version=identity,
        old=list(PRIOR.values()),
        model=panel.CHECK,
        writers=WRITERS,
        seeds=list(SEEDS),
        batch=16,
        n=N,
        tests=list(TESTS),
        inference_seed=17,
        bootstrap=[143, 10000],
    )


def inputs():
    h = load(LOCK)
    require(all(h[k] == v for k, v in constants().items()), "input binding")
    for k in ("graphs", "cases"):
        require(h[k] == digest(OUT / (k + ".json")), "input digest")
    cs = load(OUT / "cases.json")
    verify(load(OUT / "graphs.json"), cs)
    return h, cs


def checked(task):
    gid, c, g = task
    m = panel.cohort.graph_model("MAXCUT", g["n"], dict(pairs=g["edges"]))
    r = panel.cohort.checked((c, m))
    masks = study.optima(c, r, g)
    return c["id"], r, masks


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(OUT / "prepare.lock"):
        if LOCK.exists():
            h, _ = inputs()
            for k in ("references", "optima"):
                require(h[k] == digest(OUT / (k + ".json")), k)
            print("LOCKED", digest(LOCK))
            return
        print("CHECKING INPUTS", flush=True)
        seen = screen()
        print("HISTORY COMPLETE", flush=True)
        graphs = select(seen)
        print("GRAPHS COMPLETE", len(graphs), flush=True)
        cs = [question(k, v) for k, v in sorted(graphs.items())]
        verify(graphs, cs)
        roots = {model(tag)[0] for tag in WRITERS}
        require(len(roots) == 1, "common backbone")
        tok = AutoTokenizer.from_pretrained(roots.pop(), local_files_only=True)
        ids = [panel.preflight.encode(tok, c) for c in cs]
        print("READY FOR REFERENCES", len(cs), max(map(len, ids)), flush=True)
        refs, optima = {}, {}
        jobs = [(c["graph"], c, graphs[c["graph"]]) for c in cs]
        with ProcessPoolExecutor(3) as pool:
            for k, r, masks in pool.map(checked, jobs, chunksize=2):
                refs[k] = r
                optima[k] = masks
                if len(refs) % 48 == 0:
                    print("CERTIFIED", len(refs), flush=True)
        h = dict(
            constants(),
            graphs=sealed(OUT / "graphs.json", graphs),
            cases=sealed(OUT / "cases.json", cs),
            encoded=value_digest(ids),
            references=sealed(OUT / "references.json", refs),
            optima=sealed(OUT / "optima.json", optima),
        )
        print("SEALED", sealed(LOCK, h), len(cs), sum(map(len, optima.values())))


if __name__ == "__main__":
    prepare()
