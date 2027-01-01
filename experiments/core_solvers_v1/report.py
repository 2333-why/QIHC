"""Recover every expanded solution before opening the comparisons."""

from collections import Counter
from pathlib import Path
import csv
import json
import math
import shutil
import tempfile
import zipfile

import numpy as np

from . import study as s
from .study import (
    ROOT,
    N,
    SEEDS,
    CAP,
    METHODS,
    GENERAL,
    SPECIAL,
    TESTS,
    K,
    need,
    digest,
    load,
    value_digest,
    worker_lock,
    base,
    prior,
)

PIN = "6fb25a270e85135752481162520c6d5abe9b4a4e6c421cbd9905f45bc5358d38"
DIR = ROOT / "tables"
INDEX = DIR / "timings.csv"
BITS = DIR / "answers.bin"
REPORT = ROOT / "report.json"
ARCHIVE = ROOT / "pbit_core_solvers.zip"
ALSO = ("heat3", "cyclic3", "start")
POOLS = dict(zip(TESTS, (GENERAL, SPECIAL, METHODS + ("cyclic3",)), strict=True))


def read(p, h, files, name, seed, stream, method):
    f = s.file(name, seed, method)
    key = f.relative_to(s.CACHE).as_posix()
    need(files[key] == digest(f), "changed measurement")
    row = load(f)
    nonce = value_digest([h, p["dispatch"][name], name, seed, stream, method])
    need(
        row["binding"] == nonce and row["hash"] == value_digest(row["result"]),
        "binding",
    )
    return row["result"]


def collect():
    p, gs, hashes, h = s.state()
    frozen = load(s.SEAL)
    files = frozen["files"]
    need(
        h == PIN == frozen["plan"] and len(files) == N * len(SEEDS) * len(METHODS),
        "scope",
    )
    DIR.mkdir(parents=True, exist_ok=True)
    stage, payload = DIR / "index.tmp", DIR / "cuts.tmp"
    data = []
    with (
        stage.open("w", encoding="utf-8", newline="") as output,
        payload.open("wb") as dest,
    ):
        writer = None
        for i, (name, g) in enumerate(sorted(gs.items())):
            n, e = s.timed.make(name, g, K)
            for z in SEEDS:
                stream, core, ref = s.inputs(p, hashes, name, g, z, n, e)
                keep, edges, initial, b, unit, decoded, _ = core
                start = s.objective(decoded, e)
                row = dict(
                    graph=name,
                    seed=z,
                    stream=stream,
                    k=K,
                    n=n,
                    m=len(e),
                    budget=CAP,
                    vertices=len(keep),
                    edges=len(edges),
                    offset=b,
                    scale=unit,
                    start=start,
                    heat3=ref["heat3"]["stats"]["value"],
                    cyclic3=ref["cyclic3"]["stats"]["value"],
                )
                for pos, arm in enumerate(s.order(name, z)):
                    r = read(p, h, files, name, z, stream, arm)
                    s.check(r, n, e, core, full=True)
                    need(
                        all(
                            math.isfinite(r[k]) and r[k] >= 0
                            for k in ("assembly", "elapsed", "ms")
                        ),
                        "clock",
                    )
                    need(
                        r["active"] == len(keep) and r["ms"] <= r["elapsed"],
                        "stale time",
                    )
                    need(
                        r["status"] != "EXTERNAL_STOP"
                        or (
                            arm == "scip"
                            and not r["certified"]
                            and r["elapsed"] >= CAP + 1000
                        ),
                        "guard",
                    )
                    v = {
                        k: r[k]
                        for k in ("status", "assembly", "elapsed", "ms", "core", "cut")
                    }
                    v.update(
                        arm=arm,
                        position=pos,
                        proof=int(r["certified"]),
                        offset_bytes=dest.tell(),
                    )
                    buf = bytes.fromhex(r["mask"])
                    need(len(buf) * 8 == n, "packed mask")
                    dest.write(buf)
                    item = dict(**row, **v)
                    if writer is None:
                        writer = csv.DictWriter(
                            output, fieldnames=list(item), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(item)
                    data.append(item)
            if (i + 1) % 24 == 0:
                print("RECONSTRUCTED", i + 1, len(data), flush=True)
    need(len(data) == len(files), "lost results")
    for tmp, path in ((stage, INDEX), (payload, BITS)):
        if path.exists():
            need(digest(tmp) == digest(path), "mixed run")
            tmp.unlink()
        else:
            tmp.replace(path)
    return gs, data


def pool_scores(v, m, stopped):
    # Each competitor receives its full allowance. The oracle may switch on every seed.
    best = {
        a: np.maximum.reduce([v[t] for t in choices]) for a, choices in POOLS.items()
    }
    upper = {
        a: (np.where(stopped, m, b) if "scip" in POOLS[a] else b)
        for a, b in best.items()
    }
    return best, upper


def describe(a, density, available):
    need(a.shape == available.shape and np.isfinite(a).all(), "strata shape")
    return dict(
        percent=float(a.mean()),
        by_density=[float(a[density == q].mean()) for q in (0, 1)],
        nonempty=float(a[available].mean()) if available.any() else None,
    )


def summary(gs, data):
    index = {(r["graph"], r["seed"], r["arm"]): r for r in data}
    need(len(index) == len(data) == N * len(SEEDS) * len(METHODS), "coverage")
    cells = prior.cell_list(gs)
    need(len(set(cells)) == 24 and set(Counter(cells).values()) == {24}, "design")
    dens = np.array([c[1] for c in cells])

    def field(key, arm="scip"):
        return np.array([[index[g, z, arm][key] for z in SEEDS] for g in sorted(gs)])

    m = field("m")
    available = field("vertices") > 0
    need((available == available[:, :1]).all(), "active core")
    stopped = field("status") == "EXTERNAL_STOP"
    v = {a: field("cut", a) for a in METHODS}
    v.update({a: field(a) for a in ALSO})
    pooled, upper = pool_scores(v, m, stopped)
    rates = {a: 100.0 * x / m for a, x in {**v, **pooled}.items()}
    stats = {a: describe(r, dens, available) for a, r in rates.items()}
    for arm in METHODS:
        counts = Counter(field("status", arm).flatten().tolist())
        elapsed = field("elapsed", arm)[available]
        stats[arm].update(
            status=dict(sorted(counts.items())),
            proof=int(field("proof", arm).sum()),
            last_zero=int((field("ms", arm) == 0).sum()),
            improved=int((v[arm] > v["start"]).sum()),
            solve_p50_p95_max=(
                np.percentile(elapsed, [50, 95, 100]).tolist() if elapsed.size else None
            ),
            median_setup=(
                float(np.median(field("assembly", arm)[available]))
                if elapsed.size
                else None
            ),
        )
    delta = [rates["heat3"] - rates[a] for a in TESTS]
    tests = prior.paired(cells, delta, names=TESTS, seed=148)
    sensitivity = {}
    for name in TESTS:
        d = v["heat3"] - pooled[name]
        sensitivity[name] = dict(
            edges=float(d.mean()),
            lower=float((100.0 * (v["heat3"] - upper[name]) / m).mean()),
            nonempty=(
                float((100.0 * d / m)[available].mean()) if available.any() else None
            ),
        )
    return dict(
        templates=len(gs),
        runs=len(data),
        empty=int((~available[:, 0]).sum()),
        stopped=int(stopped.sum()),
        totals=stats,
        tests=tests,
        sensitivity=sensitivity,
    )


README = """# Stronger competitors on the same reduced graphs

Use graphs.json, timings.csv and answers.bin from pbit_chain_scale.zip for
the common inputs and two existing methods at k=4096. Graph, seed and k
identify a trial across archives. Each method receives the same reduced
integer problem, derived from the same relabeled graph and initial cut.
The arm names cp, highs, scip, sa, tabu and burer designate CP-SAT, HiGHS,
SCIP, single-site simulated annealing, tabu and a rank-two heuristic.
Each gets 500 ms of search only. The heat3 and cyclic3 measurements from
the other archive include construction, initialization and decoding.

timings.csv contains all six returns in actual call order within a trial.
start is the true cut obtained by extending the shared initial state on the
core. vertices and edges are the remaining problem sizes. The objective
identity is 2 * cut = offset + scale * core. Proof is an in-window certificate
or an empty core. Assembly, elapsed and ms are wall-clock milliseconds for
construction, solver exit and the last accepted core state, respectively.
The zero instant gives the initial state. Only ms can earn credit.
EXTERNAL_STOP preserves the pre-deadline callback stream. The descriptive
lower bound replaces every externally stopped result by a perfect cut.
Read n/8 bytes starting at offset_bytes in answers.bin, low bit first.
Recount the assignment on the full graph.

summary.json uses percentages of edges cut, with equal graph weights.
General takes the highest cut per graph and seed across CP-SAT, HiGHS
and SCIP. Specialized takes the highest across the other three methods.
Portfolio takes the highest across these six and cyclic3. Tests subtract
these upper envelopes from heat3 in percentage points. Each bootstrap
sample retains all seeds for each selected graph in its design stratum.
"""


def export(report):
    need(
        report["plan"] == PIN
        and report["timings"] == digest(INDEX)
        and report["answers"] == digest(BITS),
        "release inputs",
    )
    paths = [INDEX, BITS, DIR / "summary.json", DIR / "README.md"]
    paths[2].write_text(
        json.dumps(report["results"]) + "\n", encoding="utf-8", newline="\n"
    )
    paths[3].write_text(README, encoding="utf-8", newline="\n")
    header = "".join(f"{digest(p)}  {p.name}\n" for p in paths)
    when = (2027, 1, 2, 0, 0, 0)
    with tempfile.NamedTemporaryFile(dir=ROOT, delete=False, suffix=".part") as tmp:
        file = Path(tmp.name)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in paths:
                info = zipfile.ZipInfo(p.name, date_time=when)
                info.compress_type = zipfile.ZIP_DEFLATED
                with p.open("rb") as raw, z.open(info, "w") as out:
                    shutil.copyfileobj(raw, out, 2**20)
            z.writestr(zipfile.ZipInfo("SHA256SUMS", date_time=when), header)
    if ARCHIVE.exists():
        need(digest(ARCHIVE) == digest(file), "different result archive")
        file.unlink()
    else:
        file.replace(ARCHIVE)
    print("ARCHIVE", digest(ARCHIVE), ARCHIVE.stat().st_size)


def main():
    with worker_lock(ROOT / "report.lock"):
        gs, data = collect()
        results = summary(gs, data)
        report = dict(
            plan=PIN,
            frozen=digest(s.SEAL),
            timings=digest(INDEX),
            answers=digest(BITS),
            results=results,
        )
        print("REPORT", base.seal(REPORT, report), results["tests"])
        export(load(REPORT))


if __name__ == "__main__":
    main()
