"""Independent, graph- and complement-disjoint paired requests for E005-1.127."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import random
from experiments.paired_graphs_v1 import panel as prev
from experiments.binary_language_v1 import frozen
from qihc.experiment_runtime.storage import load, digest, value_digest, worker_lock
from .wording import PAIRS

OUT = prev.b.BASE / "results" / "E005-1.127_semantic"
MAN = OUT / "manifest.json"
PRIOR = "98d4fcd2a26107eb982a42833cd37d60f275353134c150edc8abab9d38e31639"
require = prev.require
sealed = prev.replay.sealed
TYPES = ("MVC", "MDS")
LABELS = dict(witness=("Yes", "No"), direct=("A", "B"))
SEEDS = tuple(prev.b.SEEDS)


def version():
    root = Path(__file__).parent
    paths = ("design.py", "query.py", "wording.py", "decode.py", "study.py", "run.sh")
    return value_digest(
        dict(
            core=prev.code(),
            solver=prev.replay.version(),
            files={k: digest(root / k) for k in paths},
        )
    )


def config():
    return dict(inputs=digest(MAN), adapter=prev.ADAPTER, batch=16)


def select():
    require(digest(prev.LOCK) == PRIOR, "prior panel")
    plan, _ = prev.inputs()
    old = load(prev.OUT / "graphs.json")
    require(
        len(old) == 72 and digest(prev.OUT / "graphs.json") == plan["graphs"],
        "prior graphs",
    )
    seen = prev.screen()
    for item in old.values():
        require(
            prev.follow.accept(seen, item["n"], dict(pairs=item["edges"])),
            "prior uniqueness",
        )
    gs = prev.choose(prev.arena.obtain(), seen)
    return {"u" + k[1:]: item for k, item in gs.items()}


def questions(graphs):
    cs = []
    for k, (g, a) in enumerate(sorted(graphs.items())):
        template = k % len(PAIRS)
        for i, task in enumerate(TYPES):
            c = prev.question(g, a, task)
            lines = c["question"].splitlines()
            words = PAIRS[template]
            lines[0] = words[0] + " " + words[i + 1]
            c.update(
                question="\n".join(lines),
                dataset="semantic",
                template=template,
                swap=bool((template + k // len(PAIRS)) % 2),
            )
            cs.append(c)
    random.Random(127017).shuffle(cs)
    return cs


def check(cs, graphs):
    require(len(PAIRS) == 12 and len(graphs) == 72, "balanced design")
    require(len(cs) == len({c["id"] for c in cs}) == 144, "requests")
    require(cs == questions(graphs), "request identity")
    require(
        Counter((v["group"], v["lo"]) for v in graphs.values())
        == Counter({(i, j): 12 for i in prev.GROUPS for j, _ in prev.SIZES}),
        "strata",
    )
    for j in range(12):
        sel = [c for c in cs if c["template"] == j]
        require(
            len(sel) == 12 and sum(c["swap"] for c in sel) == 6,
            "wording and option balance",
        )
        require(
            len({(graphs[c["graph"]]["group"], graphs[c["graph"]]["lo"]) for c in sel})
            == 6,
            "template strata",
        )
    for g in graphs:
        pair = [c for c in cs if c["graph"] == g]
        require(
            {c["family"] for c in pair} == set(TYPES)
            and len({c["question"].split("\n", 1)[1] for c in pair}) == 1
            and pair[0]["swap"] == pair[1]["swap"],
            "shared contract",
        )


def inputs():
    h = load(MAN)
    require(
        h["code"] == version()
        and h["prior"] == PRIOR
        and h["adapter"] == prev.ADAPTER
        and h["cases"] == digest(OUT / "cases.json")
        and h["graphs"] == digest(OUT / "graphs.json"),
        "frozen design",
    )
    cs = load(OUT / "cases.json")
    check(cs, load(OUT / "graphs.json"))
    return h, cs


def ids(tok, text):
    return tok.apply_chat_template(
        [dict(role="user", content=text)],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def options(tok):
    data = {}
    for mode, labels in LABELS.items():
        z = [tok.encode(x, add_special_tokens=False) for x in labels]
        require(all(len(t) == 1 for t in z) and z[0] != z[1], "one-token labels")
        data[mode] = [t[0] for t in z]
    return data


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(OUT / "prepare.lock"):
        if MAN.exists():
            h, cs = inputs()
            require(h["refs"] == digest(OUT / "references.json"), "reference check")
            print("READY", digest(MAN), len(cs))
            return
        gs = select()
        cs = questions(gs)
        check(cs, gs)
        root, _ = prev.model()
        tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        encoded = [prev.preflight.encode(tok, c) for c in cs]
        opts = options(tok)
        print("INPUTS", len(gs), len(cs), max(map(len, encoded)), opts, flush=True)
        tasks = [
            (
                c,
                prev.cohort.graph_model(
                    c["family"],
                    gs[c["graph"]]["n"],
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
            encoded=value_digest(encoded),
            options=opts,
            n=len(cs),
            seeds=list(SEEDS),
            tests=["hit", "match", "direct", "late"],
        )
        print("READY", sealed(MAN, h), flush=True)


if __name__ == "__main__":
    prepare()
