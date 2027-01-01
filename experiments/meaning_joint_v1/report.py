"""Cross each frozen base graph with every new instruction pair by exact summation."""

from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from experiments.chain_scale_v1.report import cell_list, paired
from experiments.meaning_pair_v1.audit import integrity, rows
from . import design as d, numeric, study as s
from .design import CONTRASTS, ROOT, N, TAGS, digest, load, need, sealed

NUMERIC = "8b524960f897a6f4d0493ccf6b5f5ce652760e97ddb369f859d09a40599e176e"
REPORT = ROOT / "report.json"
OUTPUT = ROOT / "pbit_joint.zip"
READERS = ("factor4", "factor2", "direct4")
FIELDS = {k: j for j, k in enumerate(s.FIELDS)}
NAMES = (
    "full",
    "sft",
    "replay",
    "equal",
    "compiler",
    "raw",
    "sample",
    "direct4",
    "late",
    "adaptive",
    "factor2",
    "known",
    "known_compiler",
)


def queries():
    meta = load(d.words.ROOT / "report.json")
    need(meta["panel"] == d.RULE_LOCK == digest(d.words.LOCK), "rule panel")
    _, given = d.words.inputs()
    texts = {c["id"]: c for c in given if c["arm"] == "new"}
    counts = {m: np.zeros((24, 2, 2), np.int64) for m in READERS}
    tokens = {k: 0 for k in READERS}
    with ZipFile(d.RULES) as z:
        need(integrity(z) == meta["checks"], "rule scores")
        choices = {}
        for r in rows(z, "decisions"):
            method = r["method"]
            if r["arm"] != "new" or method not in counts or r["tag"] != "fresh":
                continue
            c = texts[r["id"]]
            f, t, a = int(r["style"]), int(r["truth"]), int(r["pred"])
            need(
                f == c["style"]
                and c["graph"] == r["graph"]
                and c["source"] == d.words.old.prev.label(c["graph"], t)
                and t in (0, 1)
                and a in (0, 1),
                "pair",
            )
            key = method, f, c["graph"], t
            need(key not in choices, "one prediction")
            choices[key] = a
            tokens[method] += int(r["input"]) + int(r["output"])
        need(len(choices) == 2 * N * len(READERS), "all decisions")
        for (m, f, name, t), a in choices.items():
            if not t:
                counts[m][f, a, choices[m, f, name, 1]] += 1
    need(all((v.sum(axis=(1, 2)) == 24).all() for v in counts.values()), "wordings")
    return counts, {m: t / (2 * N) for m, t in tokens.items()}


def writing():
    with ZipFile(d.BASE) as z:
        writers = {tag: 0 for tag in TAGS}
        for r in d.prior.read(z, "programs"):
            writers[r["writer"]] += int(r["prompt"]) + int(r["completion"])
    return {k: v / N for k, v in writers.items()}


def crossed(hits, counts):
    # Each column indexes the choices on the two texts of one rule pair.
    # Build success counts before averaging, retaining the within-pair coupling.
    pair_counts = {k: [] for k in NAMES}
    readers = {k: "factor4" for k in NAMES}
    readers.update(factor2="factor2", direct4="direct4")
    for a, b in np.ndindex(2, 2):

        def read(tag, x, y):
            return hits[tag][:, :, 0, FIELDS[x]] + hits[tag][:, :, 1, FIELDS[y]]

        def selected(t, arm="early"):
            return read(t, arm + str(a), arm + str(b))

        def late(tag, i):
            def field(v):
                return ("early" + str(i)) if v == i else ("late" + str(i) + str(v))

            return read(tag, field(a), field(b))

        left, right = late("fresh", 0), late("fresh", 1)
        result = dict(
            full=selected("fresh"),
            sft=selected("sft"),
            replay=selected("replay"),
            equal=selected("equal"),
            compiler=selected("compiler"),
            raw=selected("fresh", "raw"),
            sample=selected("fresh", "sample"),
            direct4=selected("fresh"),
            factor2=selected("fresh"),
            late=left,
            adaptive=np.maximum(left, right),
            known=read("fresh", "early0", "early1"),
            known_compiler=read("compiler", "early0", "early1"),
        )
        for k in NAMES:
            pair_counts[k].append(result[k])
    out = {}
    for k, data in pair_counts.items():
        weights = counts[readers[k]].reshape(24, 4)
        out[k] = np.einsum("fp,pij->fij", weights, np.stack(data).astype(np.int64))
        need(
            out[k].shape == (24, N, 16) and out[k].max() <= 48 and out[k].min() >= 0,
            "success counts",
        )
    need((out["adaptive"] >= out["late"]).all(), "late oracle")
    return out


def summary(gs, hit, counts, write, short):
    data = crossed(hit, counts)
    avg = {k: v.sum(0) for k, v in data.items()}
    diffs = [avg["full"] - avg[k] for k in CONTRASTS]
    tests = paired(cell_list(gs), diffs, names=CONTRASTS, seed=158)
    for key in CONTRASTS:
        s0 = tests[key]
        s0["delta"] *= 100 / (2 * N)
        s0["ci"] = [v * 100 / (2 * N) for v in s0["ci"]]
    drop = {}
    for k in CONTRASTS:
        diff = data["full"] - data[k]
        per_wording = diff.sum(axis=(1, 2))
        rates = 100 * (diff.sum() - per_wording) / (23 * 48 * 16 * N)
        drop[k] = [float(rates.min()), float(rates.max())]
    return dict(
        graphs=N,
        styles=24,
        pairs=576,
        seeds=16,
        decisions=N * 16 * len(TAGS),
        denominator=N * 16 * 2 * N,
        totals={k: int(v.sum()) for k, v in avg.items()},
        percent={k: float(v.mean() * 100 / (2 * N)) for k, v in avg.items()},
        tests=tests,
        without_one_style=drop,
        counts={k: v.sum(0).tolist() for k, v in counts.items()},
        tokens=dict(writer=write, reader=short, full=write["fresh"] + short["factor4"]),
    )


README = """# A complete crossing of saved programs and display instructions

Read with pbit_chain.zip and pbit_words.zip, identified in parents.json.
The graph question asks for the base objective before a deployment rule is
applied. The deployment rule comprises the P and Q clauses in each new
wording. Settings.json lists the mixed links by zero-based edge indices.
Each link has a P port at its first endpoint. The second endpoint is Q for
mixed links and P everywhere else. Each vertex has a single binary switch.
Score one per link whose displayed states differ. No additional model calls
are made. Repeated input tokens are charged even if a prefix is cached.

In answers.csv, bit i of the mask is the switch at vertex i. Empty cells mean
no usable draft, counted as misses. Raw preserves any unary residuals.
Early removes them by symmetry, samples with the assumed sign, and keeps
the best conditional completion. Sample retains stochastic states. The
suffix 0 or 1 indicates the assumed relationship. Late01 samples under 0
and reads each visited block under 1. Late10 is the reverse. The four draw
hashes are for raw0, raw1, early0 and early1. No local repair is used.
Optima.json gives the two exact scores and a switched optimum per graph.

For each of 576 graphs and 16 seeds, cross every one of the 576 pairs of
new rules, retaining both requests. The writer sees the base question and
the reader sees the two rules. Use the continued reader in every comparison.
Full uses the continued writer, its factor4 predictions and early completions.
Adaptive takes the better hit count for the pair of texts over the two fixed
transition laws. It uses the same predicted reader. Known supplies the true
rule. Compiler supplies the exact base program. Comparisons in summary.json
use graph means conditional on the fixed wording panel. Trials count 9216
aggregated graph and seed positions. All contrasts use Full minus comparator.
"""


def export(result):
    folder = numeric.OUT
    names = (*numeric.FILES, "README.md", "parents.json", "summary.json")
    (folder / "README.md").write_text(README, encoding="utf-8", newline="\n")
    sealed(folder / "parents.json", result["parents"])
    sealed(folder / "summary.json", result["results"])
    checks = {f: digest(folder / f) for f in names}
    lines = "".join(h + "  " + f + "\n" for f, h in checks.items())
    part = OUTPUT.with_suffix(".part")
    with ZipFile(part, "w", ZIP_DEFLATED) as z:
        for name in (*names, "SHA256SUMS"):
            data = (
                lines.encode() if name == "SHA256SUMS" else (folder / name).read_bytes()
            )
            z.writestr(
                ZipInfo(name, date_time=(2027, 1, 2, 0, 0, 0)),
                data,
                compress_type=ZIP_DEFLATED,
            )
    if OUTPUT.exists():
        need(digest(part) == digest(OUTPUT), "immutable archive")
        part.unlink()
    else:
        part.replace(OUTPUT)
    print("RELEASE", digest(OUTPUT), OUTPUT.stat().st_size)


if __name__ == "__main__":
    need(digest(numeric.LOCK) == NUMERIC and digest(d.BASE) == d.BASE_HASH, "sources")
    gs, hit = numeric.read()
    counts, short = queries()
    stats = summary(gs, hit, counts, writing(), short)
    result = dict(
        numeric=NUMERIC,
        code=digest(Path(__file__)),
        parents={"pbit_chain.zip": d.BASE_HASH, "pbit_words.zip": digest(d.RULES)},
        results=stats,
    )
    print("REPORT", sealed(REPORT, result))
    export(result)
