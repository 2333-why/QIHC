"""Export lossless tables without host paths, job metadata or private material."""

import csv
import json
import os
from pathlib import Path
import tempfile
import zipfile

from .design import N, OUT, SEEDS, WRITERS, require, load, digest
from .pack import local
from .study import SEAL, REPORT, summarize, TAGS, END, PREFIX, ORACLE

FIELDS = (*END, *("pre_" + t for t in PREFIX))
FILES = (
    "graphs.csv",
    "programs.csv",
    "returns.csv",
    "contrasts.csv",
    "summary.json",
    "README.md",
)
KEY = """# A matched test on unseen maximum-cut questions

Each independent graph gets one wording. The 24 cells have 24 graphs apiece.
Graph identifiers are shared across all files. Endpoints are indexed from zero.
An integer mask encodes the decision of vertex i in bit i (least significant first).
A blank decision is a failure and counts as zero in every hit rate.

* graphs.csv gives the request, all original optima, and sampling information.
* programs.csv gives the four raw JSON drafts, their parses, and the deterministic
  compiler given the task and numeric edge list. Prompt and completion count language
  model tokens once per graph. SFT stops after the first training stage, replay
  repeats parents, equal uses edits and unit weights, fresh is the continued model.
* returns.csv gives every answer at 2,048 evaluations or (pre_) at 1,792 before
  repair. Each decision also has its true cut and hit indicator. Raw always uses
  the written program. Late reranks the raw pool. Native changes the conditional
  record on the same raw chain. Full uses corrected fields and record. Local is
  single-site search. Sample uses the corrected chain but saves the stochastic
  states. Explicit, orders and faces are oracle hit indicators on the raw
  prefix. A witness describes an update that attains the optimum by changing
  at least one unsampled bit. The three hashes bind the exact fixed-chain traces.
* contrasts.csv and summary.json give the eight comparisons with two-sided
  sign-flip tests and a Holm adjustment. Intervals resample graphs within each
  size, density and wording cell. All differences are in percentage points.

The tasks are synthetic. The table of all optima is used for evaluation alone.
"""


def text(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(
                    output, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)


def export():
    cs, gs, preds = local()
    report = load(REPORT)
    require(
        report["freeze"] == digest(SEAL)
        and report["rows"] == digest(OUT / "rows.json"),
        "report lineage",
    )
    rows = load(OUT / "rows.json")
    stats = summarize(rows)
    require(all(report[k] == v for k, v in stats.items()), "statistics")
    goals = load(OUT / "optima.json")

    def by_graph():
        for c, r in zip(cs, rows, strict=True):
            key = r["id"]
            require(c["graph"] == key, "graph order")
            g = gs[key]
            yield dict(
                graph=key,
                n=g["n"],
                edges=len(g["edges"]),
                density=g["density"],
                wording=g["wording"],
                draw=g["index"],
                question=c["question"],
                optimum=r["optimum"],
                masks=text(goals[c["id"]]),
            )

    def by_program():
        for c, r in zip(cs, rows, strict=True):
            for tag in TAGS:
                if tag in WRITERS:
                    p = preds[tag][c["id"]]["value"]
                    raw, model = p["raw"], p["model"]
                else:
                    from .study import compiler

                    raw, model = "", compiler(c)
                yield dict(
                    graph=r["id"],
                    writer=tag,
                    **r["data"][tag]["info"],
                    draft_text=raw,
                    program=text(model),
                )

    def by_return():
        for row in rows:
            for tag in TAGS:
                for a in row["data"][tag]["trials"]:
                    sig = a["signatures"] or {}
                    yield dict(
                        graph=row["id"],
                        writer=tag,
                        seed=a["seed"],
                        **{k + "_mask": a["answers"][k] for k in FIELDS},
                        **{k + "_cut": a["scores"][k] for k in FIELDS},
                        **{k + "_hit": a["hits"][k] for k in (*FIELDS, *ORACLE)},
                        witness=text(a["witness"]),
                        **{
                            k: sig.get(k, "")
                            for k in ("paid_before", "paid_after", "with_samples")
                        },
                    )

    def tests():
        for k, r in stats["tests"].items():
            yield dict(
                test=k,
                low=r["ci"][0],
                high=r["ci"][1],
                **{j: v for j, v in r.items() if j != "ci"},
            )

    out = OUT / "tables"
    out.mkdir(exist_ok=True)
    table(out / FILES[0], by_graph())
    table(out / FILES[1], by_program())
    table(out / FILES[2], by_return())
    table(out / FILES[3], tests())
    (out / FILES[4]).write_text(text(stats) + "\n", encoding="utf-8", newline="\n")
    (out / FILES[5]).write_text(KEY, encoding="utf-8", newline="\n")
    checks = "".join(f"{digest(out/f)}  {f}\n" for f in FILES)
    (out / "SHA256SUMS").write_text(checks, encoding="ascii", newline="\n")
    dest = OUT / "pbit_chain.zip"
    with tempfile.NamedTemporaryFile(dir=OUT, suffix=".part", delete=False) as stream:
        temp = Path(stream.name)
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED, compresslevel=7) as z:
            for name in (*FILES, "SHA256SUMS"):
                info = zipfile.ZipInfo(name, date_time=(2027, 1, 2, 0, 0, 0))
                z.writestr(
                    info, (out / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED
                )
    if dest.is_file():
        require(digest(dest) == digest(temp), "different archive")
        temp.unlink()
    else:
        os.replace(temp, dest)
    print("EXPORTED", digest(dest), N, len(SEEDS) * N * len(TAGS))
