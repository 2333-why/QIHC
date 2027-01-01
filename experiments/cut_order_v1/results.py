"""Export and analyze every recorded decision after all timing shards close."""

import csv
import hashlib
import json
from io import StringIO
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from experiments.chain_scale_v1.report import cell_list, paired
from . import large as l
from .large import ROOT, CAP, SEEDS, METHODS, SIZES, digest, need

PIN = "2c69969916e0c831b9f807defefdb097bd167a7004d8fccd9edab7efad172a40"
REPORT = ROOT / "report.json"
ARCHIVE = ROOT / "pbit_order.zip"
READ_ME = """Fixed versus shuffled color order on paired graph lifts

The base graphs are independent templates. Sizes, settings, and seeds are repeated
measurements. Compare means of fractions per graph, weighting each template equally.
The 18 two-sided tests form one Holm family. Intervals are pointwise.

graphs.json gives the base graph for each graph ID. Each edge [i,j] is replaced
by a seeded matching, followed by a global permutation. The external audit rebuilds
the graph. timings.csv includes every run with the randomized within-seed position.
Each row points to n/8 bytes at offset_bytes in answers-{k}.bin, where k is the
lift factor. Use little-endian bit order. The recorded solution has n vertices.
Times in ms are measured from the start of that run. last_ms measures the last
accepted update, elapsed_ms the return time. late counts rejected late saves.

fixed_* uses cyclic colors and conditional completion. prefix_* uses the same
color order and point updates with incremental best-prefix recording. site_* uses
ordinary site order. neutral without a prefix shuffles the colors each sweep.
heat uses a heat bath. neutral flips ties and otherwise uses the heat bath.
metro is the single-flip Metropolis rule.
"""


def scalar(v):
    return v.item() if isinstance(v, np.generic) else v


def finish(graphs, rows, draws=10000):
    cells = cell_list(graphs)
    names = sorted(graphs)
    dense = np.array([d for _, d, _ in cells])
    score, delay, stats, diffs, detail = {}, {}, {}, {}, {}
    need(len(rows) == len(names) * len(SIZES) * len(METHODS) * len(SEEDS), "coverage")
    for k in SIZES:
        denom = np.array([len(graphs[g]["edges"]) * k for g in names])[:, None]
        info = stats[str(k)] = {}
        for a in METHODS:

            def read(field):
                return np.array(
                    [[rows[g, k, s, a][field] for s in SEEDS] for g in names]
                )

            v = score[a] = read("value")
            pct = v * 100 / denom
            out = read("elapsed_ms")
            delay[a] = out > CAP
            core = read("core_vertices")
            active = core > 0
            count = read("visits")
            t = count[active] / (8 * core[active])
            info[a] = dict(
                percent=pct.mean(),
                by_density=[pct[dense == d].mean() for d in (0, 1)],
                nonempty=active.sum(),
                median_sweeps=np.median(t) if t.size else None,
                mean_sweeps=t.mean() if t.size else None,
                median_ready=np.median(read("ready_ms")),
                late=read("late").sum(),
                exits=delay[a].sum(),
                max_exit=out.max(),
                max_accept=read("last_ms").max(),
                fallback=(read("last_ms") == 0).sum(),
                no_sweep=(active & (count == 0)).sum(),
            )
        for name, (a, b) in l.CONTRASTS.items():
            key = f"{k}_{name}"
            delta = score[a] - score[b]
            diff = diffs[key] = delta * 100 / denom
            ok = ~(delay[a] | delay[b]).any(1)
            detail[key] = dict(
                edges=delta.mean(),
                density=[diff[dense == j].mean() for j in (0, 1)],
                retained=ok.sum(),
                restricted=diff[ok].mean() if ok.any() else None,
            )
    tests = paired(cells, list(diffs.values()), list(diffs), seed=161, draws=draws)
    out = dict(
        templates=len(names),
        runs=len(rows),
        totals=stats,
        tests=tests,
        sensitivity=detail,
    )
    return json.loads(json.dumps(out, default=scalar, allow_nan=False))


def collect(archive, k, p, gs, h, files, writer, rows, hashes):
    index = {name: j for j, name, b in p["tasks"] if b == k}
    filename = f"answers-{k}.bin"
    sha = hashlib.sha256()
    with archive.open(ZipInfo(filename), "w", force_zip64=True) as out:
        offset = 0
        for i, (name, g) in enumerate(sorted(gs.items()), 1):
            cpu = index[name]
            n, e = l.graph(name, g, k, p["inputs"])
            shared = {}
            for seed, pos, a, rel in l.jobs(name, k):
                file = ROOT / "runs" / rel
                need(files.pop(rel) == digest(file), "immutable trial")
                stream = l.seed_for(name, k, seed)
                row = l.measure(
                    file, l.value_digest([h, cpu, rel, pos]), n, e, stream, a
                )
                stats = row["stats"]
                ref = tuple(
                    stats[x]
                    for x in (
                        "warm",
                        "core_vertices",
                        "core_edges",
                        "offset",
                        "scale",
                        "n0",
                        "n1",
                        "n2",
                        "n3",
                    )
                )
                need(shared.setdefault(seed, ref) == ref, "initial state")
                buf = bytes.fromhex(row["answer"])
                need(len(buf) * 8 == n, "byte alignment")
                meta = [name, k, seed, a, cpu, pos, stream, n, len(e), CAP, offset]
                writer.writerow(meta + [stats[q] for q in l.engine.baseline.STATS])
                sha.update(buf)
                out.write(buf)
                offset += len(buf)
                rows[name, k, seed, a] = stats
            if i % 48 == 0:
                print("WRITTEN", k, i, len(rows), offset, flush=True)
        hashes[filename] = sha.hexdigest()


def report():
    with l.worker_lock(ROOT / "report.lock"):
        locked = l.load(l.SEAL)
        p, gs, h = l.inspect()
        need(
            h == locked["plan"] == PIN and len(locked["files"]) == l.TOTAL,
            "sealed design",
        )
        if ARCHIVE.exists():
            need(REPORT.exists(), "archive without report")
            print("EXISTING", digest(ARCHIVE), digest(REPORT))
            return
        tmp = ARCHIVE.with_suffix(".tmp")
        rows, hashes = {}, {}
        with ZipFile(tmp, "w") as z:
            text = StringIO()
            w = csv.writer(text, lineterminator="\n")
            w.writerow(
                "graph k seed arm shard position stream n m budget offset_bytes".split()
                + list(l.engine.baseline.STATS)
            )
            for k in SIZES:
                collect(z, k, p, gs, h, locked["files"], w, rows, hashes)
            need(not locked["files"] and len(rows) == l.TOTAL, "exactly once")
            result = finish(gs, rows)
            l.base.seal(REPORT, result)
            for name, b in (
                ("graphs.json", (l.INPUT / "graphs.json").read_bytes()),
                ("timings.csv", text.getvalue().encode()),
                ("summary.json", REPORT.read_bytes()),
                ("README.md", READ_ME.encode()),
            ):
                hashes[name] = hashlib.sha256(b).hexdigest()
                z.writestr(ZipInfo(name), b, compress_type=ZIP_DEFLATED)
            z.writestr(
                ZipInfo("SHA256SUMS"),
                "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())),
            )
        tmp.rename(ARCHIVE)
        print("BUILT", len(rows), digest(REPORT), digest(ARCHIVE), flush=True)


if __name__ == "__main__":
    report()
