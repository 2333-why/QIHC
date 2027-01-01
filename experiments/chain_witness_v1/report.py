"""Count true edges from restored answers, conditioning only in secondary summaries."""

from collections import Counter
import csv
import json
from pathlib import Path
import os
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import numpy as np
from . import study as s
from .study import (
    ROOT,
    TESTS,
    SEEDS,
    SCALES,
    TAGS,
    WRITERS,
    load,
    digest,
    value_digest,
    worker_lock,
    need,
    cc,
    paired,
    timed,
    engine,
)

EXPORT = ROOT / "tables"
ARCHIVE = ROOT / "pbit_chain_witness.zip"
REPORT = ROOT / "report.json"
PREVIOUS = timed.ROOT / "pbit_chain_scale.zip"


def key(tag, m):
    return tag + "_" + m


def verifies(plan, h, graphs, programs):
    stars = load(ROOT / "certificates.json")
    need(
        stars["plan"] == h and set(stars["hashes"]) == set(graphs), "certificate scope"
    )
    out = {}
    for name, g in graphs.items():
        f = ROOT / "stars" / (name + ".json")
        need(digest(f) == stars["hashes"][name], "star modified")
        a = load(f)
        w = a["result"]
        need(a["header"] == h and value_digest(w) == a["hash"], "star identity")
        prog = programs[name]
        need(s.routes(g, prog) == plan["routes"][name], "routing")
        for role, t in (("draft", prog["fresh"]["raw"]), ("sft", prog["sft"]["fixed"])):
            cc.independent(t, g["edges"], w["bounds"][role])
        for tag in WRITERS:
            need(
                w["changes"][tag]
                == dict(
                    before=cc.cubic(prog[tag]["raw"]),
                    after=cc.cubic(prog[tag]["fixed"]),
                ),
                "obstruction count",
            )
        out[name] = w
    return out


def retrieve(prior, h, hashes, name, k, z, label, method, n, predicted):
    f = s.path(name, k, z, label, method)
    rel = f.relative_to(ROOT).as_posix()
    need(hashes[rel] == digest(f), "timing changed")
    nonce = value_digest([h, rel, prior["dispatch"][name]])
    entry = load(f)
    r = entry["result"]
    need(
        entry["nonce"] == nonce
        and entry["sha"] == value_digest(r)
        and r["seed"] == timed.seed_for(name, k, z),
        "prediction binding",
    )
    return engine.check(r, n, predicted, method, timed.CAP)


def collect(p, h, graphs):
    prior, gs, ph, hashes = paired.checked_plan()
    need(graphs == gs, "different inputs")
    add = load(s.SEAL)
    need(add["plan"] == h and p["additional"] == len(add["hashes"]), "new runs")
    rows = []
    extra = []
    with (EXPORT / "additional.bin").open("wb") as binary:
        for i, (name, g) in enumerate(sorted(graphs.items())):
            flow = p["routes"][name]
            for k in SCALES:
                n, true = timed.make(name, g, k)
                need(
                    timed.base.filekey(true) == prior["hashes"][name][str(k)],
                    "true input",
                )
                inputs = {
                    label: timed.instantiate(name, g["n"], spec["edges"], k)
                    for label, spec in flow["unique"].items()
                }
                for z in SEEDS:
                    seen = {}
                    for tag, method in TAGS:
                        label = flow["labels"][tag]
                        if (label, method) not in seen:
                            if label in ("invalid", "constant"):
                                result = (0, 0)
                            else:
                                if label == "original":
                                    r = paired.read(
                                        prior, ph, hashes, name, k, n, true, z, method
                                    )
                                else:
                                    r = retrieve(
                                        prior,
                                        h,
                                        add["hashes"],
                                        name,
                                        k,
                                        z,
                                        label,
                                        method,
                                        n,
                                        inputs[label],
                                    )
                                    extra.append(
                                        dict(
                                            graph=name,
                                            k=k,
                                            n=n,
                                            seed=z,
                                            stream=r["seed"],
                                            source=label,
                                            arm=method,
                                            offset_bytes=binary.tell(),
                                            **r["stats"],
                                        )
                                    )
                                    binary.write(bytes.fromhex(r["answer"]))
                                x = engine.restore(r["answer"], n)
                                result = (
                                    int(engine.objective(x, true)),
                                    int(r["stats"]["value"]),
                                )
                            seen[label, method] = result
                        cut, pred = seen[label, method]
                        rows.append(
                            dict(
                                graph=name,
                                k=k,
                                seed=z,
                                writer=tag,
                                arm=method,
                                source=label,
                                cut=cut,
                                edges=len(true),
                                predicted=pred,
                            )
                        )
            if (i + 1) % 48 == 0:
                print("MATCHED", i + 1, len(rows), len(extra), flush=True)
    need(
        len(extra) == p["additional"]
        and len(rows) == len(gs) * len(SEEDS) * len(SCALES) * len(TAGS),
        "return count",
    )
    return rows, extra


def crossing(cuts, limits):
    win = cuts > limits[:, None]
    return dict(
        templates=int(win.all(1).sum()),
        at_least_one=int(win.any(1).sum()),
        seeds=int(win.sum()),
    )


def summarize(graphs, stars, rows, extra):
    ids = sorted(graphs)
    index = {(r["graph"], r["k"], r["seed"], r["writer"], r["arm"]): r for r in rows}
    need(
        len(index) == len(rows) == len(ids) * len(SEEDS) * len(SCALES) * len(TAGS),
        "key set",
    )
    by_tag = {}
    for tag in WRITERS:
        changes = [stars[name]["changes"][tag] for name in ids]
        labels = [
            index[name, SCALES[0], SEEDS[0], tag, "heat3"]["source"] for name in ids
        ]
        info = dict(Counter("new" if len(x) == 64 else x for x in labels))
        for when in ("before", "after"):
            masks = [d[when] for d in changes]
            info[when] = dict(
                eligible=sum(map(len, masks)),
                nonzero=sum(sum(v != 0 for v in values.values()) for values in masks),
                templates=sum(any(q.values()) for q in masks),
            )
        by_tag[tag] = info
    scores = {}
    bounds = {}
    quality = {}
    for k in SCALES:
        rates = scores[k] = {}
        measurements = quality[str(k)] = {}
        for tag, m in TAGS:

            def array(field):
                return np.array(
                    [[index[name, k, z, tag, m][field] for z in SEEDS] for name in ids]
                )

            cuts = array("cut")
            labels = array("source")
            ok = labels != "invalid"
            rate = rates[tag, m] = 100.0 * cuts / array("edges")
            need(
                np.all((rate >= 0) & (rate <= 100)) and np.all(ok[:, 0:1] == ok),
                "true cut",
            )
            measurements[key(tag, m)] = dict(
                percent=float(rate.mean()),
                valid=int(ok[:, 0].sum()),
                conditional=float(rate[ok].mean()) if ok.any() else None,
            )
            if tag == "fresh" and m == "heat3":
                wins = {}
                out = bounds[str(k)] = {}
                for role in ("draft", "sft"):
                    att = [stars[name]["bounds"][role] for name in ids]
                    limits = np.array([q["upper"] * k // cc.D for q in att])
                    wins[role] = (cuts > limits[:, None]).all(1)
                    out[role] = dict(
                        crossing(cuts, limits),
                        fallback=sum("reason" in q for q in att),
                        nontrivial=int((limits < array("edges")[:, 0]).sum()),
                    )
                out["both"] = int((wins["draft"] & wins["sft"]).sum())
                out["either"] = int((wins["draft"] | wins["sft"]).sum())
    main = scores[4096]
    tg = [
        ("sft", "heat3"),
        ("replay", "heat3"),
        ("equal", "heat3"),
        ("fresh", "heat0"),
        ("fresh", "cyclic0"),
        ("fresh", "cyclic3"),
    ]
    tests = paired.paired(
        paired.cell_list(graphs),
        [main["fresh", "heat3"] - main[item] for item in tg],
        names=TESTS,
        seed=146,
    )
    return dict(
        templates=len(ids),
        returns=len(rows),
        additional=len(extra),
        reused=sum(r["source"] == "original" for r in rows),
        routes=by_tag,
        bounds=bounds,
        quality=quality,
        tests=tests,
    )


def export(stats, rows, extra, stars):
    def table(name, r):
        with (EXPORT / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            if r:
                writer = csv.DictWriter(f, fieldnames=list(r[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(r)

    table("returns", rows)
    table("additional", extra)
    for stem, obj in (("certificates", stars), ("summary", stats)):
        (EXPORT / (stem + ".json")).write_text(
            json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    (EXPORT / "README.md").write_text(KEY, encoding="utf-8", newline="\n")
    files = [
        "README.md",
        "returns.csv",
        "additional.csv",
        "additional.bin",
        "certificates.json",
        "summary.json",
    ]
    inv = "".join(f"{digest(EXPORT/f)}  {f}\n" for f in files)
    (EXPORT / "SHA256SUMS").write_text(inv, encoding="ascii", newline="\n")
    part = ARCHIVE.with_suffix(".part")
    with ZipFile(part, "w", ZIP_DEFLATED) as archive:
        for f in [*files, "SHA256SUMS"]:
            archive.writestr(
                ZipInfo(f, date_time=(2027, 1, 2, 0, 0, 0)),
                (EXPORT / f).read_bytes(),
                compress_type=ZIP_DEFLATED,
            )
    if ARCHIVE.exists():
        need(digest(ARCHIVE) == digest(part), "changed package")
        part.unlink()
    else:
        os.replace(part, ARCHIVE)


KEY = """# Scoring writer outputs on the two graph sizes

Use the accompanying pbit_chain.zip and pbit_chain_scale.zip. The first
contains all input texts and programs. The second gives all original-graph
solutions. This file supplies additional solutions, a complete index into
both sets of assignments and integer certificates.

In returns.csv each source is either original (same normalized weighted
edges, use the matching original graph, k, seed and arm), invalid (zero
credit), constant (all bits zero) or the digest of an alternate edge list.
The last case uses additional.csv and additional.bin. Each record points
to n/8 bytes starting at offset_bytes, least significant bit first. Score
each decision on the true edges. Predicted values use integer units after
normalization. Aggregate the original fraction cut within template first.

In certificates.json draft denotes the continued writer before correction
and sft denotes the initial writer after correction. Each bound concerns
ALL maximizers of that program on ALL lifts of the given size with the
specified common wiring convention. A certificate contains a template
assignment (mask), its raw reward (score), and integer multipliers (params).
Entry zero is the nonnegative multiplier on the reward constraint. Subsequent
triples encode edge messages for 01, 10, 11 in lexicographic order of the
union of the true and predicted pairs. Subtract a message at the larger
endpoint and add it at the smaller. The listed upper must be multiplied by
k and divided by one million, rounding down. A fallback uses the edge count.
A template is certified only if all three corrected returns beat that
upper bound strictly. An unresolved template remains in the denominator.
The three-neighbor finite differences use maximization units.
"""


def main():
    with worker_lock(ROOT / "report.lock"):
        p, _, h = s.state()
        graphs, programs = s.source()
        stars = verifies(p, h, graphs, programs)
        EXPORT.mkdir(exist_ok=True)
        rows, extra = collect(p, h, graphs)
        stats = summarize(graphs, stars, rows, extra)
        export(stats, rows, extra, stars)
        out = dict(
            plan=h,
            writers=p["writers"],
            reference=digest(PREVIOUS),
            frozen=digest(s.SEAL),
            certificates=digest(ROOT / "certificates.json"),
            archive=digest(ARCHIVE),
            **stats,
        )
        print("REPORT", timed.base.seal(REPORT, out))
        print(ARCHIVE, out["archive"])
        print(stats["bounds"])
        print(stats["tests"])


if __name__ == "__main__":
    main()
