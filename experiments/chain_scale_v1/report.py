"""Recount each stored cut before computing the six graph-level paired contrasts."""

from collections import Counter
import csv
from pathlib import Path
import json
from functools import lru_cache

import numpy as np

from . import study as s
from .study import (
    ARMS,
    CAP,
    FROZEN,
    N,
    ROOT,
    SCALES,
    SEEDS,
    TESTS,
    base,
    digest,
    engine,
    load,
    need,
    plan,
    tasks,
    value_digest,
    worker_lock,
)
from experiments.feedback_routing_v1.score import holm

PIN = "3eb367b2e04a8b0ba8a7fc9c6774e064c0505269e71fe588563d4c69c3da25c2"
TARGET = ROOT / "tables"
INDEX = TARGET / "timings.csv"
MASKS = TARGET / "answers.bin"
REPORT = ROOT / "report.json"


def checked_plan():
    p, graphs, h = plan()
    locked = load(FROZEN)
    need(h == PIN and locked["plan"] == h, "wrong execution")
    hashes = {}
    for j, _ in enumerate(p["cores"]):
        path = ROOT / f"done-{j}.json"
        need(digest(path) == locked["shards"][str(j)], "manifest changed")
        entries = load(path)["hashes"]
        need(not set(hashes).intersection(entries), "duplicate return")
        hashes.update(entries)
    need(len(hashes) == N * len(SCALES) * len(SEEDS) * len(ARMS), "incomplete panel")
    return p, graphs, h, hashes


def read(p, h, hashes, name, k, n, e, seed, method):
    file = s.path(name, k, seed, method)
    key = f"{name}/{file.name}"
    nonce = value_digest([h, key, p["dispatch"][name]])
    need(hashes[key] == digest(file), "assignment modified")
    row = load(file)
    r = row["result"]
    need(
        row["nonce"] == nonce
        and row["sha"] == value_digest(r)
        and r["seed"] == s.seed_for(name, k, seed),
        "binding",
    )
    engine.check(r, n, e, method, CAP)
    return r


def graph_rows(p, h, hashes, name, k, g, e):
    n = k * g["n"]
    need(base.filekey(e) == p["hashes"][name][str(k)], "graph verification")
    seeds, structure = {}, {}
    for position, (seed, method) in enumerate(tasks(name, k)):
        r = read(p, h, hashes, name, k, n, e, seed, method)
        stats = r["stats"]
        warm = stats["warm"]
        need(seeds.setdefault(seed, warm) == warm, "shared initial state")
        key = method[-1]
        info = [
            stats[t]
            for t in (
                "n0",
                "n1",
                "n2",
                "n3",
                "offset",
                "scale",
                "odd_created",
                "core_vertices",
                "core_edges",
            )
        ]
        need(structure.setdefault(key, info) == info, "shared kernel")
        yield dict(
            graph=name,
            k=k,
            n=n,
            m=len(e),
            seed=seed,
            stream=r["seed"],
            arm=method,
            position=position % len(ARMS),
            budget=CAP,
            **stats,
        ), bytes.fromhex(r["answer"])


def collect():
    p, graphs, h, hashes = checked_plan()
    TARGET.mkdir(parents=True, exist_ok=True)
    timing = TARGET / "timings.tmp"
    masks = TARGET / "answers.tmp"
    rows = []
    with (
        timing.open("w", encoding="utf-8", newline="") as csv_out,
        masks.open("wb") as bits,
    ):
        writer = None
        for i, (name, g) in enumerate(sorted(graphs.items())):
            for k in SCALES:
                n, e = s.make(name, g, k)
                for r, buf in graph_rows(p, h, hashes, name, k, g, e):
                    need(len(buf) == (n + 7) // 8, "mask length")
                    r["offset_bytes"] = bits.tell()
                    bits.write(buf)
                    if writer is None:
                        writer = csv.DictWriter(
                            csv_out, fieldnames=list(r), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(r)
                    rows.append(r)
            if (i + 1) % 48 == 0:
                print("RECOUNTED", i + 1, len(rows), flush=True)
    need(len(rows) == len(hashes), "every return")
    for tmp, final in ((timing, INDEX), (masks, MASKS)):
        if final.exists():
            need(digest(tmp) == digest(final), "different export")
            tmp.unlink()
        else:
            tmp.replace(final)
    return graphs, rows


def pairings(large, small):
    def delta(r, a, b):
        return r[a] - r[b]

    primary = delta(large, "heat3", "heat0")
    return [
        primary,
        delta(large, "heat3", "heat2"),
        delta(large, "heat3", "cyclic0"),
        delta(large, "heat3", "cyclic3"),
        delta(large, "cyclic3", "cyclic0"),
        primary - delta(small, "heat3", "heat0"),
    ]


def paired(cells, comparisons, names=TESTS, seed=145, draws=10000):
    groups = np.array(
        [[i for i, g in enumerate(cells) if g == key] for key in sorted(set(cells))]
    )
    need(groups.size == len(cells) and len(names) == len(comparisons), "strata")
    rng = np.random.default_rng(seed)
    signed = np.stack([d.mean(axis=1) for d in comparisons], axis=1)
    obs = signed.mean(0)
    boot = np.empty((draws, len(names)))
    extreme = np.ones(len(names), dtype=int)
    for i in range(0, draws, 100):
        indices = rng.integers(
            0, groups.shape[1], size=(min(draws - i, 100), *groups.shape)
        )
        pick = groups[np.arange(len(groups))[:, None], indices]
        boot[i : i + 100] = signed[pick].mean(axis=(1, 2))
    for i in range(0, draws, 100):
        sign = 2 * rng.integers(0, 2, (min(draws - i, 100), len(cells))) - 1
        extreme += (abs(sign @ signed) >= abs(signed.sum(0)) - 1e-11).sum(0)
    results = {}
    for j, (key, d) in enumerate(zip(names, comparisons, strict=True)):
        results[key] = dict(
            delta=float(obs[j]),
            ci=np.percentile(boot[:, j], [2.5, 97.5]).tolist(),
            trials=int(d.size),
            wins=int((d > 1e-11).sum()),
            losses=int((d < -1e-11).sum()),
            graphs_won=int((signed[:, j] > 1e-11).sum()),
            graphs_lost=int((signed[:, j] < -1e-11).sum()),
            p=float(extreme[j] / (draws + 1)),
        )
    holm(list(results.values()))
    return results


def cell_list(graphs):
    return [(g["n"], g["density"], g["wording"]) for _, g in sorted(graphs.items())]


def summary(graphs, rows):
    lookup = {(r["graph"], int(r["k"]), int(r["seed"]), r["arm"]): r for r in rows}
    need(
        len(rows) == len(lookup) == N * len(SEEDS) * len(SCALES) * len(ARMS),
        "paired trials",
    )
    cells = cell_list(graphs)
    need(set(Counter(cells).values()) == {24} and len(set(cells)) == 24, "strata")
    cuts = {}
    totals = {}
    for k in SCALES:
        cuts[k] = {}
        totals[str(k)] = {}
        for method in ARMS:

            def array(key):
                return np.array(
                    [
                        [float(lookup[name, k, z, method][key]) for z in SEEDS]
                        for name in sorted(graphs)
                    ]
                )

            scores = cuts[k][method] = array("value") * 100 / array("m")
            initial = array("decoded_warm") * 100 / array("m")
            zero = array("core_vertices") == 0
            need(np.all(zero == zero[:, 0:1]), "core consistency")
            totals[str(k)][method] = dict(
                percent=float(scores.mean()),
                warm=float(initial.mean()),
                gain_over_start=float((scores - initial).mean()),
                remaining=float((array("core_vertices") / array("n")).mean()),
                ready_ms=float(array("ready_ms").mean()),
                late=int(array("late").sum()),
                empty_core=int(zero[:, 0].sum()),
                fallback=int((array("last_ms") == 0).sum()),
                no_search=int((array("visits") == 0).sum()),
                elapsed_median=float(np.median(array("elapsed_ms"))),
                elapsed_max=float(array("elapsed_ms").max()),
                by_density=[
                    float(scores[[i for i, c in enumerate(cells) if c[1] == q]].mean())
                    for q in range(2)
                ],
            )
    results = paired(cells, pairings(cuts[4096], cuts[128]))
    return dict(count=len(rows), totals=totals, tests=results)


def report():
    with worker_lock(ROOT / "report.lock"):
        graphs, rows = collect()
        stats = summary(graphs, rows)
        report = dict(
            plan=PIN,
            frozen=digest(FROZEN),
            timings=digest(INDEX),
            answers=digest(MASKS),
            **stats,
        )
        print("REPORT", base.seal(REPORT, report))
        for k, items in stats["totals"].items():
            for method, v in items.items():
                print(
                    k,
                    method,
                    round(v["percent"], 5),
                    round(v["remaining"], 5),
                    v["late"],
                    v["empty_core"],
                )
        print(stats["tests"])


if __name__ == "__main__":
    report()
