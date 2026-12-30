"""Confirm the cut mechanism on disjoint graphs under a pre-specified protocol."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.order_feedback_v1 import design as prior
from experiments.order_feedback_v1.design import (
    prev as panel,
    digest,
    value_digest,
    load,
    sealed,
    require,
    worker_lock,
)
from experiments.face_reach_v1 import study as reach
from experiments.attainable_score_v1 import enumerate_sets
from experiments.binary_language_v1 import frozen
from experiments.blind_transfer_v1 import infer

OUT = panel.b.BASE / "results/E005-1.134_cuts"
LOCK = OUT / "manifest.json"
WRITERS = {
    "fresh": panel.ADAPTER,
    "sft": "4d106e2237974767d84e1d59d4fe5b12447cf990ee61e5427d73442aeb5ab21e",
}
PAST = {
    panel.OUT: "98d4fcd2a26107eb982a42833cd37d60f275353134c150edc8abab9d38e31639",
    prior.old.OUT: prior.PRIOR,
    prior.OUT: "502dca310d6757c1f828725834c39cebb6899fa9ab3d9c6bcd2a592d6a2a34c4",
}
TESTS = ("record_minus_orders", "exact_minus_sft", "record_minus_sft")
SEEDS = tuple(range(198201, 198217))
N = 72


def version():
    source = Path(__file__).parent
    return value_digest(
        dict(
            reach=reach.version(),
            prior=prior.version(),
            files={
                p: digest(source / p)
                for p in ("design.py", "study.py", "run.sh", "decode.py")
            },
            dependencies=[
                digest(Path(m.__file__))
                for m in (enumerate_sets, panel.preflight, frozen, infer)
            ],
        )
    )


def select():
    seen = panel.screen()
    for folder, expected in PAST.items():
        lock = folder / "manifest.json"
        data = folder / "graphs.json"
        require(
            digest(lock) == expected and digest(data) == load(lock)["graphs"],
            "previous graphs",
        )
        graphs = load(data)
        require(len(graphs) == N, "past panel")
        for g in graphs.values():
            require(
                panel.follow.accept(seen, g["n"], dict(pairs=g["edges"])),
                "old duplicate",
            )
    selected = panel.choose(panel.arena.obtain(), seen)
    return {"v" + k[1:]: g for k, g in selected.items()}


def verify(graphs, cs):
    require(len(graphs) == len(cs) == len({c["id"] for c in cs}) == N, "sample")
    strata = Counter((g["group"], g["lo"]) for g in graphs.values())
    require(
        strata == Counter({(k, lo): 12 for k in panel.GROUPS for lo, _ in panel.SIZES}),
        "source and size",
    )
    for (gid, g), c in zip(sorted(graphs.items()), cs, strict=True):
        require(g["lo"] <= g["n"] <= g["lo"] + 4, "size")
        expected = panel.question(gid, g, "MAXCUT")
        expected["dataset"] = "cuts"
        require(c == expected and "for side labels." in c["question"], "request")


def model(tag):
    p = panel.preflight.lane_file(71)
    require(digest(p) == panel.CHECK, "model manifest")
    meta = load(p)["binding"]
    root = panel.b.CHECKPOINTS[tag]
    filename, h = meta["weights"][tag]
    require(
        WRITERS[tag] == h == digest(Path(filename))
        and panel.preflight.model_id(root) == meta["model"],
        "adapter",
    )
    return root, Path(filename)


def constants():
    return dict(
        code=version(),
        writers=WRITERS,
        prior=list(PAST.values()),
        source=panel.arena.DATA,
        model=panel.CHECK,
        tests=list(TESTS),
        seeds=list(SEEDS),
        batch=16,
        n=N,
    )


def inputs():
    h = load(LOCK)
    require(all(h[k] == v for k, v in constants().items()), "manifest")
    for k in ("graphs", "cases"):
        require(digest(OUT / (k + ".json")) == h[k], "panel files")
    cs = load(OUT / "cases.json")
    verify(load(OUT / "graphs.json"), cs)
    return h, cs


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(OUT / "prepare.lock"):
        if LOCK.exists():
            h, _ = inputs()
            require(digest(OUT / "references.json") == h["refs"], "references")
            print("LOCKED", digest(LOCK))
            return
        gs = select()
        cs = [panel.question(gid, g, "MAXCUT") for gid, g in sorted(gs.items())]
        for c in cs:
            c["dataset"] = "cuts"
        verify(gs, cs)
        paths = {model(tag)[0] for tag in WRITERS}
        require(len(paths) == 1, "shared backbone")
        tok = AutoTokenizer.from_pretrained(paths.pop(), local_files_only=True)
        ids = [panel.preflight.encode(tok, c) for c in cs]
        tasks = [
            (c, panel.cohort.graph_model("MAXCUT", g["n"], dict(pairs=g["edges"])))
            for c in cs
            for g in (gs[c["graph"]],)
        ]
        with ProcessPoolExecutor(3) as pool:
            refs = dict(
                zip(
                    (c["id"] for c in cs),
                    pool.map(panel.cohort.checked, tasks),
                    strict=True,
                )
            )
        h = dict(
            constants(),
            graphs=sealed(OUT / "graphs.json", gs),
            cases=sealed(OUT / "cases.json", cs),
            refs=sealed(OUT / "references.json", refs),
            encoded=value_digest(ids),
        )
        print("READY", sealed(LOCK, h), len(cs), "max tokens", max(map(len, ids)))


if __name__ == "__main__":
    prepare()
