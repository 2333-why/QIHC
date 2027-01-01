"""Score a sealed independent sample against the fixed two-clause library."""

from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import numpy as np

from experiments.chain_scale_v1.report import paired, cell_list
from experiments.meaning_joint_v1.report import queries
from experiments.meaning_pair_v1.report import table
from . import replay, exact
from .design import (
    ROOT,
    LOCK,
    N,
    SEEDS,
    TESTS,
    sealed,
    load,
    require,
    digest,
    value_digest,
    worker_lock,
)
from .replay import TAGS, FIELDS

REPORT = ROOT / "report.json"
FILES = ROOT / "tables"
ZIP = ROOT / "pbit_replication.zip"
LANG = replay.joint.RULES
PARENTS = {
    "pbit_words.zip": "c952c177d745e5d2804d863bdb84a9e851e4cb984fa12e97f5f65c8262177e70"
}
PANEL = "568426098f84f40293716d37af3d8b52ce7c2c8266bc5eb13ff0fb500a58eb97"
PROOF = "3406cd35d0733b94bfc192aee3d99e097256f8c2840abaefe9367bcf293b34b4"
POS = {k: j for j, k in enumerate(FIELDS)}
PAIRS = 576
NAMES = ("full", *TESTS, "compiler", "factor2", "known", "known_compiler", "split")


def same_edges(g, p):
    if p is None:
        return False
    direction = 1 if p[0][1] == "min" else -1
    q = [(i, j, direction * w) for i, j, w in p[0][3]]
    return (
        [list(x[:2]) for x in q] == g["edges"]
        and len({x[2] for x in q}) == 1
        and q[0][2] > 0
    )


def load_evidence():
    require(
        digest(LOCK) == PANEL and digest(exact.OUTPUT) == PROOF, "independent sample"
    )
    cfg = replay.setting()
    index = load(replay.FREEZE)
    proof = load(exact.OUTPUT)
    gs, cs, programs, models = replay.source()
    require(
        index["settings"] == cfg
        and proof["panel"] == PANEL
        and set(index["files"]) == set(proof["maxima"]) == set(gs),
        "binding",
    )
    rows = []
    hits = {t: np.zeros((N, len(SEEDS), 2, len(FIELDS)), np.int8) for t in TAGS}
    for i, key in enumerate(sorted(gs)):
        g = gs[key]
        shape = proof["maxima"][key]
        require(
            all(exact.ref.value(g, y, t) == v for t, (v, y) in enumerate(shape)),
            "reference",
        )
        p = replay.path(key)
        require(index["files"][key] == digest(p), "modified return")
        values = replay.inspect(p, replay.job(key, models[key], cfg)[2], models[key])
        for t in TAGS:
            item = programs[key, t]
            item["interactions"] = int(same_edges(g, models[key][t]))
            for j, u in enumerate(values):
                r = dict(graph=key, writer=t, seed=SEEDS[j])
                for k, a in POS.items():
                    r[k] = ""
                    if item["usable"]:
                        mask = r[k] = u[t][k]
                        for truth, (best, _) in enumerate(shape):
                            got = exact.ref.value(g, mask, truth)
                            require(got <= best, "better than certified optimum")
                            hits[t][i, j, truth, a] = int(got == best)
                for a in range(4):
                    r["draws" + str(a)] = u[t]["streams"][a] if t in u else ""
                rows.append(r)
    require(len(rows) == N * len(TAGS) * len(SEEDS), "requests")
    FILES.mkdir(exist_ok=True)
    table(FILES / "programs.csv", list(programs.values()))
    table(FILES / "answers.csv", rows)
    sealed(
        FILES / "settings.json",
        {c["graph"]: dict(gs[c["graph"]], question=c["question"]) for c in cs},
    )
    sealed(FILES / "optima.json", proof["maxima"])
    return gs, hits, programs


def per_pair(hits, a, b):
    def score(t, left, right):
        x = hits[t]
        return x[:, :, 0, POS[left]] + x[:, :, 1, POS[right]]

    def early(tag="fresh", prefix="early"):
        return score(tag, prefix + str(a), prefix + str(b))

    def late(d):
        def field(p):
            return "early" + str(d) if p == d else "late" + str(d) + str(p)

        return score("fresh", field(a), field(b))

    fixed, other = late(0), late(1)
    full = early()
    return dict(
        full=full,
        sft=early("sft"),
        raw=early(prefix="raw"),
        sample=early(prefix="sample"),
        direct4=full,
        late=fixed,
        adaptive=np.maximum(fixed, other),
        compiler=early("compiler"),
        factor2=full,
        known=score("fresh", "early0", "early1"),
        known_compiler=score("compiler", "early0", "early1"),
        split=0.5 * (early(prefix="split0") + early(prefix="split1")),
    )


def combine(hits, counts):
    parts = [per_pair(hits, a, b) for a, b in np.ndindex(2, 2)]
    result = {}
    for key in NAMES:
        reader = key if key in ("factor2", "direct4") else "factor4"
        weights = counts[reader].reshape(24, 4)
        require((weights.sum(axis=1) == 24).all(), "style counts")
        result[key] = np.einsum(
            "fp,pij->fij", weights.astype(float), np.stack([q[key] for q in parts])
        )
    return result


def summarize(gs, data, programs, counts, tokens):
    agg = {k: v.sum(0) for k, v in data.items()}
    denom = 2 * PAIRS * len(gs) * len(SEEDS)
    diff = [agg["full"] - agg[k] for k in TESTS]
    tests = paired(cell_list(gs), diff, names=TESTS, seed=159)
    drop = {}
    for k, t in tests.items():
        t["delta"] *= 100 / (2 * PAIRS)
        t["ci"] = [x * 100 / (2 * PAIRS) for x in t["ci"]]
        groups = (data["full"] - data[k]).sum(axis=(1, 2))
        rest = 100 * (groups.sum() - groups) / (denom * 23 / 24)
        drop[k] = [float(rest.min()), float(rest.max())]
    drafts = {}
    for t in TAGS:
        drafts[t] = {
            f: sum(r[f] for (_, writer), r in programs.items() if writer == t)
            for f in ("parsed", "usable", "interactions", "prompt", "completion")
        }
    full = (
        sum(drafts["fresh"][k] for k in ("prompt", "completion")) / len(gs)
        + tokens["factor4"]
    )
    return dict(
        graphs=len(gs),
        seeds=len(SEEDS),
        pairs=PAIRS,
        denominator=denom,
        totals={k: float(a.sum()) for k, a in agg.items()},
        percent={k: float(100 * a.sum() / denom) for k, a in agg.items()},
        tests=tests,
        without_one_style=drop,
        drafts=drafts,
        reader=tokens,
        tokens=full,
        counts={k: v.sum(0).tolist() for k, v in counts.items()},
    )


README = """# Independent confirmation on 1,152 graphs

The inputs for each program are in settings.json. Mixed lists zero-based
edge indices. On rule 1 these links reward equality. Rule 0 uses inequality
everywhere. Optima gives two (optimum, witness) pairs in this order.
Integer masks put vertex 0 at the least significant bit. Failed programs
have blank responses and always score zero. The two parts of the input are
independent. Cross every graph with all 576 pairs in the new panel of
pbit_words.zip using the continued reader. Keep each graph as one unit.

In answers.csv raw, early and sample use the predicted suffix for sampling
and reading. Raw disables exchange. Sample disables conditional completion.
Late01 samples on 0 and reads on 1, with the analogous convention for 10.
Split ij samples the first eight chains on i and the others on 1-i.
The common final reader uses j. Tie scores favor the first half. We report
the mean of both splits. Draw digests bind all 38 states of all 16 chains
under raw 0, raw 1, corrected 0 and corrected 1. Seeds range from 259301
through 259316. Adaptive selects the better of two common assumptions using
both true hit indicators after reading. The six tests hold the word library
fixed and average over seeds before resampling the graphs.
"""


def archive(result):
    (FILES / "README.md").write_text(README, encoding="utf8", newline="\n")
    sealed(FILES / "parents.json", PARENTS)
    sealed(FILES / "summary.json", result)
    names = [
        "settings.json",
        "optima.json",
        "programs.csv",
        "answers.csv",
        "README.md",
        "parents.json",
        "summary.json",
    ]
    checks = "".join(digest(FILES / n) + "  " + n + "\n" for n in names)
    part = ZIP.with_suffix(".part")
    with ZipFile(part, "w", ZIP_DEFLATED) as z:
        for key in names + ["SHA256SUMS"]:
            raw = checks.encode() if key == "SHA256SUMS" else (FILES / key).read_bytes()
            z.writestr(
                ZipInfo(key, date_time=(2027, 1, 2, 0, 0, 0)),
                raw,
                compress_type=ZIP_DEFLATED,
            )
    if ZIP.exists():
        require(digest(part) == digest(ZIP), "different archive")
        part.unlink()
    else:
        part.replace(ZIP)
    print("RELEASE", digest(ZIP), ZIP.stat().st_size)


def run():
    with worker_lock(ROOT / "report.lock"):
        gs, hits, programs = load_evidence()
        require(digest(LANG) == PARENTS[LANG.name], "word library")
        counts, tokens = queries()
        data = combine(hits, counts)
        result = summarize(gs, data, programs, counts, tokens)
        record = dict(
            panel=PANEL,
            proof=PROOF,
            frozen=digest(replay.FREEZE),
            source=digest(replay.decode.manifest),
            code=digest(Path(__file__)),
            parents=PARENTS,
            results=result,
        )
        print("REPORT", sealed(REPORT, record))
        archive(result)


if __name__ == "__main__":
    run()
