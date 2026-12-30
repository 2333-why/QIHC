"""Read only hash-checked programs and returned decisions. No solver is run."""

from pathlib import Path
import numpy as np

from experiments.feedback_timing_v1 import study as trace
from experiments.paired_graphs_v1 import study as paired
from experiments.named_selection_v1 import study as named
from experiments.optimum_counts_v1 import study as counts
from experiments.contract_feedback_v1.projection import project
from experiments.semantic_check_v1.audit import enumerate_graph, labels, read
from qihc.experiment_runtime.storage import digest, load, value_digest

require = trace.require
ROOT = trace.ROOT / "E005-1.131_attainable"
SEEDS = tuple(trace.base.SEEDS)
PINS = {
    "New": "e38f0f3414e55de4b5cd158a0d25613a49dceb9db4fa343b014f33f115553d8e",
    "Paired": "df83de1b627b0647cc80e3af373c05c83b722eb6162d4e6c14dff4a55ad8dfd5",
    "Named": "cf8097587748601af2868b0b11052d27c987721ba7f5635523e419bbb1299687",
    "counts": "256d5986f54b781666dcc4a1237a540e2f16b850c7b05e3b8d30c780f501fbc9",
}


def revision():
    here = Path(__file__).parent
    files = ("sources.py", "enumerate_sets.py", "study.py", "run.sh")
    other = here.parents[0]
    dependencies = [
        "paired_graphs_v1/panel.py",
        "paired_graphs_v1/study.py",
        "semantic_check_v1/audit.py",
        "named_selection_v1/study.py",
        "named_relations_v1/vote.py",
        "contract_feedback_v1/report.py",
    ]
    return value_digest(
        [
            trace.version(),
            {f: digest(here / f) for f in files},
            {f: digest(other / f) for f in dependencies},
        ]
    )


def source(panel):
    """Return cases, references, per-fit source rows and frozen trace digests."""
    if panel == "New":
        d = trace.OUT
        meta = read(d / "report.json", PINS[panel])
        cs = trace.inputs()
        refs = read(
            trace.base.OUT / "references.json", load(trace.base.MAN)["references"]
        )
        fr = read(d / "frozen.json", meta["archive"])
        require(meta["plan"] == fr["plan"], "new archive")
        rows = read(d / "rows.json", meta["rows"])
        keys = fr["hashes"]
        require(keys.keys() == rows.keys() == trace.PINS.keys(), "fits")
    elif panel == "Paired":
        d = paired.OUT
        meta = read(d / "report.json", PINS[panel])
        m, cs = paired.panel.inputs()
        require(meta["manifest"] == digest(paired.LOCK), "paired manifest")
        refs = read(d / "references.json", m["refs"])
        fr = read(d / "traces/frozen.json", meta["traces"])
        rows = {"q32": read(d / "rows.json", meta["rows"])}
        keys = {"q32": fr["hashes"]}
    else:
        require(panel == "Named", "panel")
        d = named.OUT
        meta = read(d / "report.json", PINS[panel])
        cs, _, key = named.setup()
        require(meta["manifest"] == key, "named manifest")
        refs = read(
            named.old.OUT / "references.json", load(named.old.MAN)["references"]
        )
        fr = read(d / "frozen.json", meta["frozen"])
        items = read(d / "rows.json", meta["rows"])
        keys = fr["hashes"]
        rows = {t: [u for u in items if u["tag"] == t] for t in named.REPORTS}
        require(rows.keys() == keys.keys(), "named fits")
    ids = {x["id"] for x in cs}
    require(
        len(ids) == len(cs) == {"New": 432, "Paired": 288, "Named": 300}[panel],
        "questions",
    )
    by = {}
    for tag, group in rows.items():
        require(
            len(group) == len(cs) and ids == {r["id"] for r in group} == set(keys[tag]),
            "row coverage",
        )
        by[tag] = {r["id"]: r for r in group}
    return cs, refs, by, keys


def new_counts():
    p = counts.ROOT / "fresh"
    meta = read(p / "report.json", PINS["counts"])
    return {r["id"]: r["gold"] for r in read(p / "rows.json", meta["rows"])}


def check_paired(cs, optima):
    m, _ = paired.panel.inputs()
    gs = read(paired.OUT / "graphs.json", m["graphs"])
    for g, item in gs.items():
        table = enumerate_graph(item["n"], item["edges"])
        for c in cs:
            if c["graph"] != g:
                continue
            valid, score, v = labels(table, c["family"])
            require(
                np.flatnonzero(valid & (score == v)).tolist() == optima[c["id"]],
                "all graph optima",
            )
        del table, valid, score


def read_trace(panel, tag, c, sha):
    i = c["id"]
    if panel == "New":
        rec = read(trace.record(tag, c), sha)
        data = rec["data"]
        pred = read(trace.files(tag)[0] / (i + ".json"), rec["binding"]["prediction"])
        require(
            data["id"] == i == pred["case_id"] and rec["hash"] == value_digest(data),
            "new path",
        )
    elif panel == "Paired":
        rec = read(paired.stored(c), sha)
        data = rec["content"]["trace"]
        pred = read(
            paired.frozen.prediction(paired.OUT, c), rec["binding"]["prediction"]
        )
        require(
            rec["binding"]["case"] == i == pred["case_id"]
            and rec["hash"] == value_digest(rec["content"]),
            "graph path",
        )
    else:
        rec = read(named.file(tag, c), sha)
        data = rec["data"]
        pred = read(named.old.file(tag, c), rec["binding"]["hashes"][0])
        require(
            pred["id"] == i == rec["binding"]["id"]
            and rec["hash"] == value_digest(data),
            "named path",
        )
    raw = pred["value"]["model"]
    corrected = (
        named.vote.project(c["question"], raw)[1]
        if panel == "Named"
        else project(c["question"], raw)[0]
    )
    return raw, corrected, data


def pick(panel, data, arm, j):
    a = "raw" if arm == "late" else arm
    if panel == "Named":
        r = data["seeds"][j][a]
        return r["pool"], r["reranked" if arm == "late" else "answer"]
    r = data["choices"][a][j]
    return r["pool"], r["corrected" if arm == "late" else "online"]
