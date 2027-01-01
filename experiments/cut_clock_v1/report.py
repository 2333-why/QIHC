"""Rebuild every graph, score expanded bit vectors, and run the six frozen tests."""

from collections import Counter
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

from experiments.chain_witness_v1.audit import integrity, rows
from experiments.core_solvers_v1 import report as controls
from . import study as s
from .study import (
    ARMS,
    CAP,
    EXPECTED,
    N,
    ROOT,
    SCALES,
    SEEDS,
    TESTS,
    base,
    digest,
    load,
    need,
    reference,
    value_digest,
    worker_lock,
)

PIN = "959c266dc196f96a7baea89c3f85f9ffab73d152deee11c3d58adc1e2af42c75"
SCALE = s.old.ROOT / "pbit_chain_scale.zip"
SOURCE = Path(os.environ["QIHC_CHAIN"]) / "pbit_chain.zip"
REF = "c62899bc6d5110a2e6179c8685c5abb90b8a3e2d5f96207f6e1b8c2e324c8b86"
TEXT = "df9113f73f13814bcfe5eb41baf8a3de559497f35142d3a088e32b3fa7ca459b"
DIR = ROOT / "tables"
INDEX = DIR / "timings.csv"
BITS = DIR / "answers.bin"
BINDING = ROOT / "collected.json"
REPORT = ROOT / "report.json"
ARCHIVE = ROOT / "pbit_clock.zip"
PAIR = (
    (8192, "neutral", "heat"),
    (8192, "neutral", "site_neutral"),
    (8192, "neutral", "site_metro"),
    (8192, "heat", "site_heat"),
    (4096, "neutral", "heat3"),
    (4096, "neutral", "portfolio"),
)


def consistent(r, shared):
    # Times may differ. Compare initialization only for runs completing each stage.
    for fields, instant in [
        (("warm",), "warm_ms"),
        (
            (
                "core_vertices",
                "core_edges",
                "offset",
                "scale",
                "n0",
                "n1",
                "n2",
                "n3",
                "odd_created",
            ),
            "eliminated_ms",
        ),
        (("decoded_warm",), "ready_ms"),
    ]:
        if r[instant] <= CAP:
            for field in fields:
                need(
                    shared.setdefault(field, r[field]) == r[field],
                    "different start " + field,
                )


def collect():
    p, graphs, weights, h = s.state()
    seal = load(s.SEAL)
    files = seal["files"]
    need(h == seal["plan"] == PIN and len(files) == EXPECTED, "sealed panel")
    DIR.mkdir(parents=True, exist_ok=True)
    parts = DIR / "partial.csv", DIR / "partial.bin"
    order = s.old.layout(graphs, len(s.CORES))
    count = 0
    with (
        parts[0].open("w", encoding="utf-8", newline="") as tab,
        parts[1].open("wb") as masks,
    ):
        for i, (name, g) in enumerate(sorted(graphs.items())):
            for k in SCALES:
                n, edges = s.generate(name, g, k, "gold", weights)
                for tag in ("gold", "new") if name in weights else ("gold",):
                    objective = (
                        edges
                        if tag == "gold"
                        else s.generate(name, g, k, tag, weights)[1]
                    )
                    check = p["inputs"][s.group_key(name, k, tag)]
                    need(
                        len(objective) == check["m"]
                        and base.filekey(objective) == check["sha"],
                        "input",
                    )
                    for seed, pos, arm in s.sequence(name, k, tag):
                        if pos == 0:
                            shared = {}
                        rel = s.key(name, k, tag, seed, arm)
                        path = s.CACHE / rel
                        stream = s.seed_for(name, k, seed)
                        need(digest(path) == files[rel], "changed record")
                        nonce = value_digest([h, order[name], rel, pos])
                        row = s.measurement(
                            path, nonce, n, objective, stream, arm, False
                        )
                        stats = row["stats"]
                        need(set(stats) == set(s.engine.baseline.STATS), "fields")
                        consistent(stats, shared)
                        raw = bytes.fromhex(row["answer"])
                        need(len(raw) * 8 == n, "bits")
                        score = s.old.objective(s.old.restore(row["answer"], n), edges)
                        need(tag == "new" or score == stats["value"], "original")
                        item = dict(
                            graph=name,
                            k=k,
                            n=n,
                            m=len(edges),
                            tag=tag,
                            writer=p["labels"][name],
                            seed=seed,
                            stream=stream,
                            arm=arm,
                            position=pos,
                            budget=CAP,
                            **stats,
                            original_cut=score,
                            offset_bytes=masks.tell(),
                        )
                        if not count:
                            writer = csv.DictWriter(
                                tab, fieldnames=list(item), lineterminator="\n"
                            )
                            writer.writeheader()
                        writer.writerow(item)
                        masks.write(raw)
                        count += 1
            if not (i + 1) % 24:
                print("RECOUNTED", i + 1, count, flush=True)
    need(count == EXPECTED, "completeness")
    for temp, dest in zip(parts, (INDEX, BITS)):
        if dest.exists():
            need(digest(temp) == digest(dest), "table disagreement")
            temp.unlink()
        else:
            temp.replace(dest)
    print("COLLECTED", base.seal(BINDING, binding()))


def binding():
    return dict(
        plan=digest(s.PLAN),
        frozen=digest(s.SEAL),
        timings=digest(INDEX),
        answers=digest(BITS),
    )


def comparison_data(gs):
    # Check the references against one another, then join on the graph and seed.
    need(digest(SCALE) == REF and digest(SOURCE) == TEXT, "source archives")
    old = {}
    with ZipFile(SCALE) as z:
        for r in rows(z, "timings"):
            if r["k"] == "4096" and r["arm"] in ("heat3", "cyclic3"):
                t = (r["graph"], int(r["seed"]), r["arm"])
                need(t not in old, "old duplicates")
                old[t] = (
                    int(r["value"]),
                    float(r["elapsed_ms"]) > CAP,
                    int(r["m"]),
                    int(r["stream"]),
                )
    keyset = {(name, z) for name in gs for z in SEEDS}
    need(
        set(old) == {(*u, a) for u in keyset for a in ("heat3", "cyclic3")},
        "reference coverage",
    )
    pool = {}
    stop = set()
    with ZipFile(controls.ARCHIVE) as z:
        checks = integrity(z)
        crep = load(controls.REPORT)
        need(
            crep["plan"] == controls.PIN
            and crep["timings"] == checks["timings.csv"]
            and crep["answers"] == checks["answers.bin"],
            "controls",
        )
        for r in rows(z, "timings"):
            name, seed, arm = r["graph"], int(r["seed"]), r["arm"]
            u = name, seed
            need(
                u in keyset and arm in controls.METHODS and int(r["k"]) == 4096, "trial"
            )
            for method in ("heat3", "cyclic3"):
                value, over, m, stream = old[(*u, method)]
                need(
                    value == int(r[method])
                    and m == int(r["m"]) == 4096 * len(gs[name]["edges"])
                    and stream == int(r["stream"]) == s.seed_for(name, 4096, seed),
                    "upstream mismatch",
                )
            if r["status"] == "EXTERNAL_STOP":
                need(arm == "scip", "watchdog")
                stop.add(u)
            d = pool.setdefault(u, {})
            need(arm not in d, "control duplicate")
            d[arm] = int(r["cut"])
        need(
            set(pool) == keyset
            and all(set(c) == set(controls.METHODS) for c in pool.values()),
            "control coverage",
        )

    def matrix(f):
        return np.array([[f((name, z)) for z in SEEDS] for name in sorted(gs)])

    values = dict(
        heat3=matrix(lambda u: old[(*u, "heat3")][0]),
        portfolio=matrix(lambda u: max(old[(*u, "cyclic3")][0], *pool[u].values())),
    )
    return values, matrix(lambda u: old[(*u, "heat3")][1]), matrix(lambda u: u in stop)


def tables():
    with INDEX.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k not in {"graph", "tag", "writer", "arm"}:
                    r[k] = float(v) if k.endswith("_ms") or k == "guard" else int(v)
            yield r


def describe(cut, end, m, vertices, visits, late, elapsed, dens, ready):
    selected = vertices > 0
    sweeps = visits[selected] / (vertices[selected] * 8)
    rate = 100 * cut / m
    return dict(
        percent=float(rate.mean()),
        by_density=[float(rate[dens == q].mean()) for q in (0, 1)],
        nonempty=float(rate[selected].mean()) if selected.any() else None,
        writer=float((100 * end / m).mean()),
        mean_sweeps=float(sweeps.mean()) if sweeps.size else None,
        median_sweeps=float(np.median(sweeps)) if sweeps.size else None,
        late=int(late.sum()),
        exits=int((elapsed > CAP).sum()),
        max_exit=float(elapsed.max()),
        median_ready=float(np.median(ready)),
    )


def analyze(graphs, labels, rows_in, prior, ref_exit, stopped):
    index = {(r["graph"], r["k"], r["tag"], r["seed"], r["arm"]): r for r in rows_in}
    need(len(index) == EXPECTED, "coverage")
    cells = reference.cell_list(graphs)
    need(
        len(cells) == N
        and len(set(cells)) == 24
        and set(Counter(cells).values()) == {24},
        "strata",
    )
    names = sorted(graphs)
    dens = np.array([c[1] for c in cells])
    totals, vals, over, sizes = {}, {}, {}, {}
    for k in SCALES:
        vals[k], over[k], totals[str(k)] = {}, {}, {}
        m = sizes[k] = np.array([[k * len(graphs[g]["edges"])] for g in names])
        for a in ARMS:

            def field(t, written=False):
                def extract(g, z):
                    tag = "gold"
                    if written:
                        if labels[g] == "invalid":
                            return 0
                        if labels[g] != "original":
                            tag = "new"
                    return index[g, k, tag, z, a][t]

                return np.array([[extract(g, z) for z in SEEDS] for g in names])

            c = vals[k][a] = field("original_cut")
            w = field("original_cut", True)
            e = field("elapsed_ms")
            over[k][a] = e > CAP
            need(
                np.all((0 <= c) & (c <= m) & (0 <= w) & (w <= m))
                and np.array_equal(field("m"), np.broadcast_to(m, c.shape)),
                "cut range",
            )
            totals[str(k)][a] = describe(
                c,
                w,
                m,
                field("core_vertices"),
                field("visits"),
                field("late"),
                e,
                dens,
                field("ready_ms"),
            )
    vals[4096].update(prior)
    over[4096]["heat3"] = ref_exit
    # The six externally timed search calls have deliberately different exit rules.
    # Only the new arm is subject to the exit-time diagnostic in this comparison.
    over[4096]["portfolio"] = np.zeros_like(ref_exit)
    sens = {}
    delta = []
    for name, (k, x, y) in zip(TESTS, PAIR, strict=True):
        d = vals[k][x] - vals[k][y]
        diff = 100.0 * d / sizes[k]
        delta.append(diff)
        keep = ~(over[k][x] | over[k][y]).any(axis=1)
        sens[name] = dict(
            edges=float(d.mean()),
            retained=int(keep.sum()),
            restricted=float(diff[keep].mean()) if keep.any() else None,
            density=[float(diff[dens == q].mean()) for q in (0, 1)],
        )
    perfect = np.where(stopped, sizes[4096], prior["portfolio"])
    sens["portfolio"]["perfect"] = float(
        (100.0 * (vals[4096]["neutral"] - perfect) / sizes[4096]).mean()
    )
    return dict(
        templates=len(cells),
        runs=len(index),
        external_stops=int(stopped.sum()),
        totals=totals,
        tests=reference.paired(cells, delta, names=TESTS, seed=152),
        sensitivity=sens,
    )


README = """# Clock-matched binary search

Use pbit_chain.zip for programs.csv, pbit_chain_scale.zip for graphs.json and
the per-seed heat3 and cyclic3 cuts at k=4096, and pbit_core_solvers.zip for
the other six competitors. summary.json lists each required SHA-256 digest.

Rows in timings.csv correspond to actual runs. For a cut, read n/8 bytes at
offset_bytes from answers.bin and unpack bits least significant first. Regenerate
each matching and the final permutation from graph and k as in the scale release.
The two sizes use different random permutations. m and original_cut refer to
the original unweighted graph. value and core statistics refer to the solver
input. All times are in ms. Only incumbents recorded by 500 ms count. An exit
can be late even when a previously recorded incumbent is valid.

The gold panel uses the original interactions. For the continued writer, reuse
gold when writer = original and score zero when writer = invalid. Otherwise use
the new panel with the signed edges identified by writer, the SHA-256 hash of
the normalized, sorted list of triples. Every answer is evaluated on the
original graph. The two panels share observations.

One seed, graph, size and panel identify a block of six shuffled methods.
heat, neutral and metro update independent sets and retain their conditional
maxima. The site_ variants visit single sites cyclically and retain the best
prefix. neutral changes only zero-gain heat-bath moves to deterministic flips.
metro uses the Metropolis acceptance probability. All use the same elapsed-time
schedule on the degree-three reduced graph and the same eight-lane representation.
visits counts lane updates. Divide by eight times the core size for full sweeps.

The six paired tests use gold. At 8192 compare neutral minus heat, site_neutral
and site_metro, then heat minus site_heat. At 4096 compare neutral minus heat3
and minus the per-seed best of cyclic3 and the six external competitors.
Differences are percentage points, averaged first over three seeds, then over
graphs. Density groups are sparse then dense. Sweep counts exclude empty cores.
restricted drops any graph with an exit beyond 500 ms for a compared internal
method. External solvers have a separate exit rule. perfect gives each external
watchdog interruption credit for all edges. These are sensitivity checks.
"""


def export(report):
    info_path = DIR / "summary.json"
    note_path = DIR / "README.md"
    info_path.write_text(
        json.dumps(
            dict(sources=report["sources"], **report["results"]), allow_nan=False
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    note_path.write_text(README, encoding="utf-8", newline="\n")
    paths = [INDEX, BITS, info_path, note_path]
    header = "".join(f"{digest(p)}  {p.name}\n" for p in paths)
    when = (2027, 1, 2, 0, 0, 0)
    with NamedTemporaryFile(dir=ROOT, delete=False, suffix=".part") as tmp:
        path = Path(tmp.name)
        with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
            for p in paths:
                info = ZipInfo(p.name, date_time=when)
                info.compress_type = ZIP_DEFLATED
                with p.open("rb") as src, z.open(info, "w") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
            z.writestr(ZipInfo("SHA256SUMS", date_time=when), header)
    if ARCHIVE.exists():
        need(digest(path) == digest(ARCHIVE), "different archive")
        path.unlink()
    else:
        path.replace(ARCHIVE)
    print("ARCHIVE", digest(ARCHIVE), ARCHIVE.stat().st_size)


def score():
    p, graphs, weights, h = s.state()
    b = binding()
    need(h == PIN and b == load(BINDING), "sealed tables")
    values, late, stopped = comparison_data(graphs)
    results = analyze(graphs, p["labels"], tables(), values, late, stopped)
    sources = {p.name: digest(p) for p in (SOURCE, SCALE, controls.ARCHIVE)}
    report = dict(**b, sources=sources, results=results)
    print("REPORT", base.seal(REPORT, report), results["tests"])
    export(load(REPORT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["collect", "score"])
    with worker_lock(ROOT / "report.lock"):
        {"collect": collect, "score": score}[parser.parse_args().action]()
