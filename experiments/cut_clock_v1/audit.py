"""Rebuild every matching from portable graph and program tables and verify the clock comparison."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np
from experiments.chain_scale_v1.audit import need, key, rebuild, SEEDS, DATA
from experiments.chain_witness_v1.audit import integrity, rows, route, signed
from qihc.experiment_runtime.paired_audit import check_equal, recalculate

ARMS = ("heat", "neutral", "metro", "site_heat", "site_neutral", "site_metro")
SIZES = (4096, 8192)
EXTERNAL = {"scip", "highs", "cp", "burer", "sa", "tabu"}
SOURCES = ("pbit_chain.zip", "pbit_chain_scale.zip", "pbit_core_solvers.zip")


def identify(z, gs):
    routes = {}
    for r in rows(z, "programs"):
        if r["writer"] != "fresh":
            continue
        g = r["graph"]
        need(g not in routes, "duplicate program")
        _, projection = signed(r, gs[g])
        routes[g] = route(projection, gs[g])
    total = Counter("other" if len(x) == 64 else x for x, y in routes.values())
    need(
        set(routes) == set(gs)
        and total == {"original": 540, "invalid": 22, "other": 14},
        "program mapping",
    )
    return routes


def existing(z1, z2, gs):
    cuts = defaultdict(dict)
    late = {}
    ended = set()
    for r in rows(z1, "timings"):
        u = (r["graph"], int(r["seed"]))
        a = r["arm"]
        if int(r["k"]) != 4096 or a not in ("heat3", "cyclic3"):
            continue
        need(a not in cuts[u] and float(r["last_ms"]) <= 500, "internal control")
        cuts[u][a] = int(r["value"])
        if a == "heat3":
            late[u] = float(r["elapsed_ms"]) > 500
    for r in rows(z2, "timings"):
        u = r["graph"], int(r["seed"])
        a = r["arm"]
        need(
            a in EXTERNAL
            and a not in cuts[u]
            and int(r["k"]) == 4096
            and int(r["m"]) == len(gs[u[0]]["edges"]) * 4096,
            "upstream trial",
        )
        need(
            all(int(r[k]) == cuts[u][k] for k in ("heat3", "cyclic3"))
            and float(r["ms"]) <= 500,
            "reference",
        )
        cuts[u][a] = int(r["cut"])
        if r["status"] == "EXTERNAL_STOP":
            need(a == "scip", "external limit")
            ended.add(u)
    need(
        set(cuts) == set(late) == {(name, s) for name in gs for s in SEEDS}
        and all(set(d) == EXTERNAL | {"heat3", "cyclic3"} for d in cuts.values()),
        "upstream coverage",
    )

    def arr(f):
        return np.array([[f((name, s)) for s in SEEDS] for name in sorted(gs)])

    return (
        dict(
            heat3=arr(lambda u: cuts[u]["heat3"]),
            portfolio=arr(lambda u: max(v for k, v in cuts[u].items() if k != "heat3")),
        ),
        arr(lambda u: late[u]),
        arr(lambda u: u in ended),
    )


def decode(r, n, x, y, alt, raw):
    need(n == len(raw) * 8 == int(r["n"]) and len(x) == int(r["m"]), "answer width")
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
    cut = int(np.count_nonzero(bits[x] ^ bits[y]))
    need(int(r["original_cut"]) == cut, "true cut")
    score = cut
    if alt is not None:
        u, v, w = alt
        score = int(w[bits[u] != bits[v]].sum())
    need(
        score == int(r["value"]) and score >= int(r["decoded_warm"]),
        "program objective",
    )
    start, reduced, ready, stop, total, last = [
        float(r[q + "_ms"])
        for q in ("warm", "eliminated", "ready", "search_stop", "elapsed", "last")
    ]
    need(
        all(map(math.isfinite, [start, reduced, ready, stop, total, last]))
        and 0 <= start <= reduced <= ready <= total,
        "setup time",
    )
    need(
        0 <= last <= min(total, 500)
        and int(r["budget"]) == 500
        and (last > 0 or not bits.any()),
        "cutoff",
    )
    need(
        int(r["late"]) >= 0
        and (start > 500 or int(r["decoded_warm"]) >= int(r["warm"])),
        "fallback",
    )
    core = int(r["core_vertices"])
    count = int(r["visits"])
    need(
        0 <= core <= n and core + sum(int(r["n" + str(j)]) for j in range(4)) == n,
        "remaining vertices",
    )
    need(
        (count >= 0 and count % (8 * core) == 0) if core else count == 0, "sweep units"
    )
    need(not count or ready <= stop <= total, "search time")
    if not core:
        need(
            int(r["core_edges"]) == 0
            and (ready > 500 or score * 2 == int(r["offset"])),
            "fully reduced",
        )
    return cut


def decisions(z, gs, routes):
    it = iter(rows(z, "timings"))
    table = {}
    size = 0
    with z.open("answers.bin") as masks:
        for i, (name, g) in enumerate(sorted(gs.items())):
            label, edges = routes[name]
            for k in SIZES:
                n = g["n"] * k
                x, y = rebuild(name, g, k)
                for tag in ("gold", "new") if len(label) == 64 else ("gold",):
                    alt = None
                    if tag == "new":
                        u, v = rebuild(name, g, k, [e[:2] for e in edges])
                        alt = u, v, np.repeat([e[2] for e in edges], k).astype(np.int64)
                    for s in SEEDS:
                        stream = key("trial", "E005-1.145", name, k, s) or 1
                        order = list(ARMS)
                        random.Random(
                            key("E005-1.152", "order", name, k, tag, s)
                        ).shuffle(order)
                        shared = {}
                        for j, a in enumerate(order):
                            r = next(it)
                            need(
                                (
                                    r["graph"],
                                    int(r["k"]),
                                    int(r["seed"]),
                                    r["tag"],
                                    r["arm"],
                                )
                                == (name, k, s, tag, a)
                                and r["writer"] == label
                                and int(r["position"]) == j
                                and int(r["stream"]) == stream,
                                "schedule",
                            )
                            need(int(r["offset_bytes"]) == size, "packed location")
                            raw = masks.read(n // 8)
                            size += len(raw)
                            score = decode(r, n, x, y, alt, raw)
                            if float(r["ready_ms"]) <= 500:
                                for f in (
                                    "warm",
                                    "core_vertices",
                                    "core_edges",
                                    "offset",
                                    "scale",
                                    "decoded_warm",
                                ):
                                    need(
                                        shared.setdefault(f, r[f]) == r[f],
                                        "common start",
                                    )
                            table[name, k, s, tag, a] = (
                                score,
                                int(r["core_vertices"]),
                                int(r["visits"]),
                                int(r["late"]),
                                float(r["elapsed_ms"]),
                                float(r["ready_ms"]),
                            )
            if (i + 1) % 48 == 0:
                print("AUDITED", i + 1, len(table), flush=True)
        need(
            not masks.read(1) and next(it, None) is None and len(table) == 21240,
            "coverage",
        )
    return table


def summary(gs, routes, table, external, elapsed, stopped):
    names = sorted(gs)
    strata = defaultdict(list)
    dense = []
    for i, name in enumerate(names):
        g = gs[name]
        strata[g["n"], g["density"], g["wording"]].append(i)
        dense.append(g["density"])
    need(
        len(strata) == 24 and {len(x) for x in strata.values()} == {24}, "design strata"
    )
    dense = np.array(dense)
    cuts, delays, edges, totals = {}, {}, {}, {}
    for k in SIZES:
        edges[k] = np.array([[len(gs[g]["edges"]) * k for z in SEEDS] for g in names])
        totals[str(k)] = {}
        for a in ARMS:
            gold = np.array([[table[g, k, s, "gold", a] for s in SEEDS] for g in names])
            v, n, visits, late, exit_ms, ready = np.moveaxis(gold, -1, 0)

            def get(g, z):
                which = routes[g][0]
                if which == "invalid":
                    return 0
                return table[g, k, z, "gold" if which == "original" else "new", a][0]

            written = np.array([[get(g, s) for s in SEEDS] for g in names])
            cuts[k, a] = v
            delays[k, a] = exit_ms > 500
            rates = 100 * v / edges[k]
            active = n > 0
            loops = visits[active] / 8 / n[active]
            totals[str(k)][a] = dict(
                percent=rates.mean(),
                writer=(100 * written / edges[k]).mean(),
                by_density=[rates[dense == i].mean() for i in range(2)],
                nonempty=rates[active].mean() if active.any() else None,
                mean_sweeps=loops.mean() if len(loops) else None,
                median_sweeps=np.median(loops) if len(loops) else None,
                late=late.sum(),
                exits=delays[k, a].sum(),
                max_exit=exit_ms.max(),
                median_ready=np.median(ready),
            )
    for a, value in external.items():
        cuts[4096, a] = value
        delays[4096, a] = elapsed if a == "heat3" else np.zeros_like(stopped)
    contrasts = dict(
        zero=(8192, "neutral", "heat"),
        same_neutral=(8192, "neutral", "site_neutral"),
        cyclic=(8192, "neutral", "site_metro"),
        same_heat=(8192, "heat", "site_heat"),
        previous_heat=(4096, "neutral", "heat3"),
        portfolio=(4096, "neutral", "portfolio"),
    )
    diff = {}
    detail = {}
    for keyname, (k, left, right) in contrasts.items():
        raw = cuts[k, left] - cuts[k, right]
        change = diff[keyname] = raw * 100 / edges[k]
        good = np.logical_not(
            delays[k, left].any(axis=1) | delays[k, right].any(axis=1)
        )
        detail[keyname] = dict(
            edges=raw.mean(),
            retained=good.sum(),
            restricted=change[good].mean() if good.any() else None,
            density=[change[dense == i].mean() for i in range(2)],
        )
    prop = diff["portfolio"].copy()
    prop[stopped] = 100 * (cuts[4096, "neutral"][stopped] / edges[4096][stopped] - 1)
    detail["portfolio"]["perfect"] = prop.mean()
    return dict(
        templates=len(names),
        runs=len(table),
        external_stops=stopped.sum(),
        totals=totals,
        tests=recalculate(diff, strata, 152),
        sensitivity=detail,
    )


def audit(text, scale, controls, clock):
    with (
        ZipFile(text) as w,
        ZipFile(scale) as s,
        ZipFile(controls) as c,
        ZipFile(clock) as z,
    ):
        integrity(z)
        stats = json.loads(z.read("summary.json"))
        hashes = stats.pop("sources")
        for path, expected in zip((text, scale, controls), SOURCES, strict=True):
            with path.open("rb") as f:
                need(
                    hashlib.file_digest(f, "sha256").hexdigest() == hashes[expected],
                    "release linkage",
                )
        need(integrity(s)["graphs.json"] == DATA, "graphs")
        integrity(w)
        integrity(c)
        gs = json.loads(s.read("graphs.json"))
        routes = identify(w, gs)
        prior = existing(s, c, gs)
        table = decisions(z, gs, routes)
        check_equal(summary(gs, routes, table, *prior), stats, "clock study")
        print("VERIFIED", len(gs), len(table), len(stats["tests"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("text", "scale", "controls", "clock"):
        p.add_argument(name, type=Path)
    audit(**vars(p.parse_args()))
