"""Four requests per held-out graph. Only the numeric edge list comes from GraphArena."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib, random

from experiments.blind_transfer_v1 import common as b, preflight, cohort, replay
from experiments.named_relations_v1 import data as arena, common as names
from experiments.structural_policy_v1 import cohort as follow
from experiments.feedback_timing_v1 import study as timing
from qihc.experiment_runtime.storage import digest, load, value_digest, worker_lock

require = b.require
OUT = b.BASE / "results/E005-1.125_graphs"
LOCK = OUT / "manifest.json"
ADAPTER = "8a38b7905ba965a34e60d1e34dad1697ac2c3679144e3d4ed18af54f6c7af71b"
CHECK = "ab818d9aee3716e96f1919443007333f3b1124d41face37a47cf5576837d202f"
FOLLOW = "69f68410c9d3f6fd8fd379ae084f9ec72e1c74ded09b32ebe7e0ea6f0c810ded"
TEXT = {
    "MIS": "These links describe a network of stations. Open as many stations as possible. No link may have an open station at both ends.",
    "MVC": "These links describe a network of stations. Open as few stations as possible. Every link needs an open station at one or both ends.",
    "MDS": "These links describe a network of stations. Open as few stations as possible. Every station that stays closed needs a direct link to an open station.",
    "MAXCUT": "These links describe a network of stations. Assign one of two channels to each station. Make as many links as possible connect stations on different channels. The two groups can have any size.",
}
FAMILIES = tuple(TEXT)
GROUPS = ("MIS", "MVC", "MCP")
SIZES = ((15, 19), (20, 24))
N = 72


def code():
    here = Path(__file__).parent
    return value_digest(
        [
            timing.version(),
            {
                f: digest(here / (f + ".py"))
                for f in (
                    "panel",
                    "study",
                    "../blind_transfer_v1/cohort",
                    "../binary_language_v1/frozen",
                    "../named_relations_v1/data",
                    "../named_relations_v1/common",
                    "../structural_policy_v1/cohort",
                    "../confirm_v1/audit/check",
                )
            },
        ]
    )


def screen():
    require(
        digest(b.MAN) == names.PARENT and digest(follow.MAN) == FOLLOW, "prior panels"
    )
    _, old = b.inputs()
    history = b.OLD / "cases.json"
    require(
        digest(b.OLD / "manifest.json") == b.PARENT
        and digest(history) == load(b.OLD / "manifest.json")["cases"],
        "prior history",
    )
    seen = cohort.prior()
    cohort.add_history(seen, load(history) + old + follow.panel())
    _, prior = names.inputs()
    for c in prior:
        n, e, z = names.relation(c["question"])
        for arcs in (e, z):
            seen.insert(n, dict(pairs=sorted(arcs)))
    return seen


def choose(data, seen):
    orders = {}
    for t in GROUPS:
        source = data[t]["hard"]
        require(len(source) == 500, "source size")
        for lo, hi in SIZES:
            index = sorted(
                range(len(source)),
                key=lambda i: hashlib.sha256(
                    f"qihc-125-{t}-{lo}-{i}".encode()
                ).digest(),
            )
            keep = 0
            for i in index:
                text = source[i]
                try:
                    n, edges, _ = names.relation(text)
                except ValueError:
                    continue
                if not lo <= n <= hi:
                    continue
                p = dict(pairs=[list(x) for x in sorted(edges)])
                if not follow.accept(seen, n, p):
                    continue
                arena.shape(text)
                gid = f"g{len(orders):03d}"
                orders[gid] = dict(
                    group=t,
                    index=i,
                    n=n,
                    edges=p["pairs"],
                    lo=lo,
                    question_hash=hashlib.sha256(text.encode()).hexdigest(),
                )
                keep += 1
                if keep == 12:
                    break
            require(keep == 12, "balanced selection")
    require(len(orders) == N, "graph count")
    return orders


def question(gid, a, t):
    n = a["n"]
    # Use the standard contract and a different request. No original answer is exposed.
    c = cohort.wrap(
        t,
        n,
        dict(pairs=a["edges"]),
        "novel",
        0,
        "n" + gid + "-" + str(FAMILIES.index(t)),
        gid,
    )
    _, contract, payload = c["question"].splitlines()
    c["question"] = "\n".join([TEXT[t], contract, payload])
    c["dataset"] = "paired"
    c["graph"] = gid
    return c


def check(cs):
    require(len(cs) == len({c["id"] for c in cs}) == N * 4, "id set")
    graphs = sorted({c["graph"] for c in cs})
    require(len(graphs) == N, "graph count")
    for g in graphs:
        group = [c for c in cs if c["graph"] == g]
        require(Counter(c["family"] for c in group) == Counter(FAMILIES), "requests")
        require(len({c["question"].splitlines()[-1] for c in group}) == 1, "edge list")
        require(
            len(
                {
                    c["question"].splitlines()[1]
                    for c in group
                    if c["family"] != "MAXCUT"
                }
            )
            == 1,
            "membership convention",
        )
        require(
            all(c["question"].splitlines()[0] == TEXT[c["family"]] for c in group),
            "wording",
        )
    return graphs


def model():
    ck = preflight.lane_file(71)
    require(digest(ck) == CHECK, "model metadata")
    m = load(ck)["binding"]
    f = Path(m["weights"]["fresh"][0])
    root = b.CHECKPOINTS["fresh"]
    require(
        digest(f) == ADAPTER == m["weights"]["fresh"][1]
        and preflight.model_id(root) == m["model"],
        "checkpoint",
    )
    return root, f


def inputs():
    h = load(LOCK)
    require(
        h["code"] == code()
        and h["adapter"] == ADAPTER
        and h["source"] == arena.DATA
        and h["cases"] == digest(OUT / "cases.json")
        and h["graphs"] == digest(OUT / "graphs.json"),
        "changed inputs",
    )
    cs = load(OUT / "cases.json")
    check(cs)
    return h, cs


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(OUT / "prepare.lock"):
        if LOCK.exists():
            h, cs = inputs()
            require(h["refs"] == digest(OUT / "references.json"), "changed references")
            print("READY", digest(LOCK), len(cs))
            return
        graphs = choose(arena.obtain(), screen())
        cs = [question(g, a, t) for g, a in graphs.items() for t in FAMILIES]
        random.Random(301225).shuffle(cs)
        check(cs)
        root, _ = model()
        tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        ids = [preflight.encode(tok, c) for c in cs]
        print("SELECTED", len(cs), max(map(len, ids)), flush=True)
        tasks = [
            (
                c,
                cohort.graph_model(
                    c["family"],
                    len(c["variable_names"]),
                    dict(pairs=graphs[c["graph"]]["edges"]),
                ),
            )
            for c in cs
        ]
        with ProcessPoolExecutor(3) as pool:
            refs = dict(
                zip(
                    [c["id"] for c in cs],
                    pool.map(cohort.checked, tasks, chunksize=3),
                    strict=True,
                )
            )
        h = dict(
            code=code(),
            source=arena.DATA,
            adapter=ADAPTER,
            check=CHECK,
            prior=[names.PARENT, digest(names.MAN), FOLLOW],
            graphs=replay.sealed(OUT / "graphs.json", graphs),
            cases=replay.sealed(OUT / "cases.json", cs),
            refs=replay.sealed(OUT / "references.json", refs),
            encoded=value_digest(ids),
            n=N,
            seeds=list(b.SEEDS),
        )
        print("READY", replay.sealed(LOCK, h), len(cs), flush=True)


if __name__ == "__main__":
    prepare()
