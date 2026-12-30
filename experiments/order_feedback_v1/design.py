"""Freeze source data, partitions, model and hypotheses before decoding."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random

from experiments.semantic_check_v1 import design as old
from experiments.semantic_check_v1.design import (
    require,
    prev,
    load,
    digest,
    value_digest,
    worker_lock,
    sealed,
    SEEDS,
)
from .wording import request, FRAMES, STYLES

OUT = prev.b.BASE / "results" / "E005-1.130_order"
MAN = OUT / "manifest.json"
PRIOR = "839d38b9a5092f6c592b5d5c6ce8cf91426b739fe2bbe51e9278f6f1bc90dd81"
LANES = (0, 1)
TESTS = {
    "gain": ("exchange", "structural", "hits"),
    "order": ("exchange", "direct", "hits"),
    "timing": ("exchange", "late", "hits"),
    "model": ("exchange", "structural", "match"),
    "anchor": ("incumbent", "structural", "hits"),
    "placement": ("incumbent", "direct", "hits"),
}


def version():
    folder = Path(__file__).parent
    paths = ("run.sh", "design.py", "wording.py", "decode.py", "study.py", "audit.py")
    return value_digest(
        dict(core=old.version(), policy={n: digest(folder / n) for n in paths})
    )


def select():
    seen = prev.screen()
    require(digest(old.MAN) == PRIOR, "prior version")
    for root, (meta, _) in ((prev.OUT, prev.inputs()), (old.OUT, old.inputs())):
        require(digest(root / "graphs.json") == meta["graphs"], "prior graph data")
        for g in load(root / "graphs.json").values():
            require(
                prev.follow.accept(seen, g["n"], dict(pairs=g["edges"])),
                "repeated graph",
            )
    fresh = prev.choose(prev.arena.obtain(), seen)
    return {"h" + k[1:]: v for k, v in fresh.items()}


def questions(graphs):
    items = []
    for i, (gid, g) in enumerate(sorted(graphs.items())):
        domain, t = divmod(i, len(FRAMES))
        for family in old.TYPES:
            for style in STYLES:
                c = prev.question(gid, g, family)
                lines = c["question"].splitlines()
                lines[0] = request(t, family, style)
                c.update(
                    id=c["id"] + "-" + style,
                    dataset="order",
                    question="\n".join(lines),
                    template=t,
                    style=style,
                    swap=bool((domain + t // 2) % 2),
                    lane=(domain + t) % 2,
                )
                items.append(c)
    random.Random(130017).shuffle(items)
    return items


def verify(cs, gs):
    require(len(gs) == 72 and len(cs) == len({c["id"] for c in cs}) == 288, "size")
    require(cs == questions(gs), "requests")
    require(
        Counter((g["group"], g["lo"]) for g in gs.values())
        == Counter({(t, lo): 12 for t in prev.GROUPS for lo, _ in prev.SIZES}),
        "strata",
    )
    for g in gs:
        sub = [c for c in cs if c["graph"] == g]
        require(
            len(sub) == 4
            and len(
                {(x["lane"], x["swap"], x["question"].split("\n", 1)[1]) for x in sub}
            )
            == 1,
            "paired",
        )
        require(
            {(c["style"], c["family"]) for c in sub}
            == {(s, f) for s in STYLES for f in old.TYPES},
            "crossing",
        )
    require(
        Counter((c["lane"], c["swap"]) for c in cs)
        == Counter({(k, b): 72 for k in LANES for b in [True, False]}),
        "lane and order",
    )
    for j in range(12):
        group = [c for c in cs if c["template"] == j]
        require(
            len(group) == 24
            and sum(c["swap"] for c in group) == sum(c["lane"] for c in group) == 12,
            "counterbalance",
        )
        require(
            len({(gs[c["graph"]]["group"], gs[c["graph"]]["lo"]) for c in group}) == 6,
            "templates",
        )


def inputs():
    h = load(MAN)
    require(
        h["code"] == version()
        and h["prior"] == PRIOR
        and h["adapter"] == prev.ADAPTER
        and h["source"] == prev.arena.DATA
        and h["graphs"] == digest(OUT / "graphs.json")
        and h["cases"] == digest(OUT / "cases.json")
        and h["tests"] == list(TESTS),
        "frozen design",
    )
    cs = load(OUT / "cases.json")
    verify(cs, load(OUT / "graphs.json"))
    return h, cs


def subset(cs, k):
    require(k in LANES, "lane")
    return [c for c in cs if c["lane"] == k]


def folder(k):
    require(k in LANES, "lane")
    return OUT / ("lane" + str(k))


def config(k):
    return dict(manifest=digest(MAN), adapter=prev.ADAPTER, lane=k, batch=16)


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(OUT / "prepare.lock"):
        if MAN.is_file():
            h, cs = inputs()
            require(h["refs"] == digest(OUT / "references.json"), "reference lock")
            print("READY", digest(MAN), len(cs))
            return
        gs = select()
        cs = questions(gs)
        verify(cs, gs)
        root, _ = prev.model()
        tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        ids = [[prev.preflight.encode(tok, c) for c in subset(cs, j)] for j in LANES]
        opts = old.options(tok)["direct"]
        print(
            "INPUTS", len(cs), [max(map(len, lane)) for lane in ids], opts, flush=True
        )
        tasks = [
            (
                c,
                prev.cohort.graph_model(
                    c["family"],
                    len(c["variable_names"]),
                    dict(pairs=gs[c["graph"]]["edges"]),
                ),
            )
            for c in cs
        ]
        with ProcessPoolExecutor(3) as pool:
            refs = dict(
                zip(
                    [c["id"] for c in cs],
                    pool.map(prev.cohort.checked, tasks, chunksize=2),
                    strict=True,
                )
            )
        h = dict(
            code=version(),
            prior=PRIOR,
            adapter=prev.ADAPTER,
            source=prev.arena.DATA,
            graphs=sealed(OUT / "graphs.json", gs),
            cases=sealed(OUT / "cases.json", cs),
            refs=sealed(OUT / "references.json", refs),
            encoded=[value_digest(a) for a in ids],
            labels=opts,
            n=len(cs),
            seeds=list(SEEDS),
            tests=list(TESTS),
        )
        print("READY", sealed(MAN, h), flush=True)


if __name__ == "__main__":
    prepare()
