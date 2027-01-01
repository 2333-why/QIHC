"""Reconstruct lifts, schedules, cut values and inferential statistics from a release."""

from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import argparse
import json
import random

import numpy as np

from experiments.chain_scale_v1.audit import key, need, rebuild
from experiments.chain_witness_v1.audit import rows, integrity
from experiments.cut_clock_v1.audit import decode
from qihc.experiment_runtime.paired_audit import check_equal, recalculate

SHA = "d8ee9cb55973f2de00185b7670a281c202e48f527b737702d3517a99046123c3"
STUDY = "E005-1.161"
GRAPH_RULE = "E005-1.145"
SEEDS = (3659, 3761, 3863)
SCALES = (8192, 16384)
ARMS = (
    "fixed_neutral",
    "neutral",
    "site_metro",
    "prefix_metro",
    "prefix_neutral",
    "site_neutral",
    "fixed_heat",
    "prefix_heat",
    "site_heat",
    "fixed_metro",
)
PAIRS = (
    ("order", 0, 1),
    ("classic", 0, 2),
    ("prefix_m", 0, 3),
    ("prefix_n", 0, 4),
    ("plain_n", 0, 5),
    ("prefix_h", 6, 7),
    ("plain_h", 6, 8),
    ("matched_m", 9, 3),
    ("law", 0, 9),
)


def verify(z, gs):
    by_hash = sorted(gs, key=lambda g: key("dispatch", GRAPH_RULE, g))
    cpu = {g: i % 4 for i, g in enumerate(by_hash)}
    table = {}
    rd = iter(rows(z, "timings"))
    for k in SCALES:
        with z.open(f"answers-{k}.bin") as masks:
            offset = 0
            for i, name in enumerate(sorted(gs), 1):
                g = gs[name]
                n = g["n"] * k
                x, y = rebuild(name, g, k)
                for s in SEEDS:
                    order = list(ARMS)
                    random.Random(key(STUDY, name, k, s)).shuffle(order)
                    init = {}
                    for j, a in enumerate(order):
                        r = next(rd)
                        need(
                            (r["graph"], int(r["k"]), int(r["seed"]), r["arm"])
                            == (name, k, s, a)
                            and int(r["shard"]) == cpu[name]
                            and int(r["position"]) == j
                            and int(r["stream"])
                            == (key("trial", GRAPH_RULE, name, k, s) or 1),
                            "schedule",
                        )
                        need(
                            int(r["offset_bytes"]) == offset, "position in answer file"
                        )
                        buf = masks.read(n // 8)
                        offset += len(buf)
                        cut = decode(
                            dict(r, original_cut=r["value"]), n, x, y, None, buf
                        )
                        for f in (
                            "warm",
                            "core_vertices",
                            "core_edges",
                            "n0",
                            "n1",
                            "n2",
                            "n3",
                            "offset",
                            "scale",
                        ):
                            need(
                                init.setdefault(f, r[f]) == r[f],
                                "common initial cut and reduction",
                            )
                        if float(r["ready_ms"]) <= 500:
                            need(
                                init.setdefault("profile", r["decoded_warm"])
                                == r["decoded_warm"],
                                "common decoded warm start",
                            )
                        table[name, k, s, a] = (
                            cut,
                            int(r["core_vertices"]),
                            int(r["visits"]),
                            int(r["late"]),
                            float(r["ready_ms"]),
                            float(r["elapsed_ms"]),
                            float(r["last_ms"]),
                        )
                if i % 96 == 0:
                    print("CHECKED", k, i, len(table), offset, flush=True)
            need(not masks.read(1), "unused bits")
    need(next(rd, None) is None and len(table) == 69120, "coverage")
    return table


def count(gs, table, draws=10000):
    groups = defaultdict(list)
    names = sorted(gs)
    for i, name in enumerate(names):
        g = gs[name]
        groups[g["n"], g["density"], g["wording"]].append(i)
    dense = np.array([gs[g]["density"] for g in names])
    diffs, totals, detail = {}, {}, {}
    for k in SCALES:
        m = np.array([k * len(gs[g]["edges"]) for g in names])
        full = np.array(
            [[[table[g, k, s, a] for s in SEEDS] for g in names] for a in ARMS]
        )
        cut, core, visits, late, setup, wall, accepted = np.moveaxis(full, -1, 0)
        p = 100 * cut / m[None, :, None]
        totals[str(k)] = {}
        for j, a in enumerate(ARMS):
            rows = core[j] != 0
            loops = visits[j][rows] / core[j][rows] / 8
            totals[str(k)][a] = dict(
                percent=p[j].mean(),
                by_density=[p[j, dense == d].mean() for d in range(2)],
                nonempty=len(loops),
                median_sweeps=np.median(loops) if len(loops) else None,
                mean_sweeps=loops.mean() if len(loops) else None,
                median_ready=np.median(setup[j]),
                late=late[j].sum(),
                exits=(wall[j] > 500).sum(),
                max_exit=wall[j].max(),
                max_accept=accepted[j].max(),
                fallback=(accepted[j] == 0).sum(),
                no_sweep=(loops == 0).sum(),
            )
        for what, i, j in PAIRS:
            field = str(k) + "_" + what
            change = cut[i] - cut[j]
            diff = diffs[field] = (100 * change.T / m).T
            clean = np.maximum(wall[i], wall[j]).max(1) <= 500
            detail[field] = dict(
                edges=change.mean(),
                density=[diff[dense == d].mean() for d in range(2)],
                retained=clean.sum(),
                restricted=diff[clean].mean() if clean.any() else None,
            )
    return dict(
        templates=len(gs),
        runs=len(table),
        totals=totals,
        tests=recalculate(diffs, groups, 161, draws=draws),
        sensitivity=detail,
    )


def audit(path):
    with ZipFile(path) as z:
        files = integrity(z)
        need(files["graphs.json"] == SHA, "immutable input")
        gs = json.loads(z.read("graphs.json"))
        need(len(gs) == 1152, "graph count")
        t = verify(z, gs)
        expected = json.loads(z.read("summary.json"))
        check_equal(count(gs, t), expected, "confirmation")
        print("VERIFIED", len(gs), len(t), len(expected["tests"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    audit(ap.parse_args().archive)
