"""Recreate all large inputs, verify all decisions and redo the comparisons using only the two releases."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np

from experiments.chain_scale_v1.audit import (
    validate,
    key,
    need,
    SEEDS,
    rebuild,
    DATA,
)
from experiments.chain_witness_v1.audit import integrity, rows

GENERAL = ("cp", "scip", "highs")
SPECIAL = ("sa", "tabu", "burer")
PAID = GENERAL + SPECIAL
POOLS = {"general": GENERAL, "specialized": SPECIAL, "portfolio": PAID + ("cyclic3",)}
K = 4096


def match(v, w):
    if v is None or w is None:
        return v is w
    return np.allclose(v, w, rtol=0, atol=1e-10)


def scored(r, buf, x, y):
    a = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little")
    cut = int((a[x] != a[y]).sum())
    need(len(a) == int(r["n"]) and int(r["m"]) == len(x), "size")
    need(cut == int(r["cut"]) and cut >= int(r["start"]), "original cut")
    need(
        2 * cut == int(r["offset"]) + int(r["scale"]) * int(r["core"]),
        "map to original",
    )
    ms, elapsed, prep = [float(r[k]) for k in ("ms", "elapsed", "assembly")]
    proof = int(r["proof"])
    need(all(math.isfinite(t) and t >= 0 for t in (ms, elapsed, prep)), "clock")
    need(
        ms <= 500 == int(r["budget"])
        and proof in (0, 1)
        and elapsed >= ms
        and (elapsed >= 500 or proof),
        "cutoff",
    )
    empty = int(r["vertices"]) == 0
    need(empty == (r["status"] == "EMPTY"), "empty flag")
    if empty:
        need(
            ms == elapsed == prep == 0
            and proof
            and int(r["core"]) == 0
            and cut == int(r["start"]),
            "trivial",
        )
    if r["status"] == "EXTERNAL_STOP":
        need(elapsed >= 1500 and proof == 0 and r["arm"] == "scip", "external stop")
    return cut


def resample(delta, cells, B=10000):
    groups = np.array([cells[k] for k in sorted(cells)])
    rng = np.random.default_rng(148)
    per_graph = np.stack([r.sum(1) / r.shape[1] for r in delta], axis=1)
    obs = per_graph.mean(0)
    boot = []
    for i in range(0, B, 40):
        u = rng.integers(groups.shape[-1], size=(min(40, B - i), *groups.shape))
        v = np.take_along_axis(groups[None], u, axis=2).reshape(len(u), -1)
        boot.append(per_graph[v].mean(1))
    interval = np.quantile(np.concatenate(boot), [0.025, 0.975], axis=0)
    tail = np.ones(len(delta))
    for i in range(0, B, 40):
        signs = rng.integers(2, size=(min(40, B - i), len(per_graph))) * 2 - 1
        tail += (abs(signs @ per_graph) >= abs(per_graph.sum(0)) - 1e-11).sum(0)
    p = tail / (B + 1)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    return [
        dict(
            delta=obs[i],
            ci=interval[:, i],
            trials=v.size,
            wins=(v > 1e-11).sum(),
            losses=(v < -1e-11).sum(),
            graphs_won=(per_graph[:, i] > 1e-11).sum(),
            graphs_lost=(per_graph[:, i] < -1e-11).sum(),
            p=p[i],
            holm=adjusted[i],
        )
        for i, v in enumerate(delta)
    ]


def verify(stats, values, m, active, stopped, cells, density, logs):
    need(
        stats["templates"] == len(m)
        and stats["runs"] == len(logs)
        and stats["empty"] == (~active[:, 0]).sum()
        and stats["stopped"] == stopped.sum(),
        "counts",
    )
    need(set(stats["tests"]) == set(stats["sensitivity"]) == set(POOLS), "test names")
    delta = []
    for pool, arms in POOLS.items():
        top = np.stack([values[a] for a in arms]).max(0)
        values[pool] = top
        d = values["heat3"] - top
        r = 100.0 * d / m
        delta.append(r)
        bound = np.where(stopped, m, top) if "scip" in arms else top
        led = stats["sensitivity"][pool]
        need(
            match(led["edges"], d.mean())
            and match(led["lower"], (100 * (values["heat3"] - bound) / m).mean())
            and match(led["nonempty"], r[active].mean() if active.any() else None),
            "sensitivity",
        )
    need(set(values) == set(stats["totals"]), "method set")
    for a, v in values.items():
        q = 100.0 * v / m
        record = stats["totals"][a]
        need(
            match(record["percent"], q.mean())
            and match(record["by_density"], [q[density == k].mean() for k in (0, 1)])
            and match(record["nonempty"], q[active].mean() if active.any() else None),
            "averages",
        )
        if a in PAID:
            sub = [r for r in logs if r["arm"] == a]
            clock = [r for r in sub if int(r["vertices"]) > 0]
            need(
                Counter(r["status"] for r in sub) == record["status"]
                and sum(int(r["proof"]) for r in sub) == record["proof"]
                and sum(float(r["ms"]) == 0 for r in sub) == record["last_zero"]
                and (v > values["start"]).sum() == record["improved"],
                "solver status",
            )
            if clock:
                need(
                    match(
                        record["solve_p50_p95_max"],
                        np.quantile(
                            [float(r["elapsed"]) for r in clock], [0.5, 0.95, 1]
                        ),
                    )
                    and match(
                        record["median_setup"],
                        np.median([float(r["assembly"]) for r in clock]),
                    ),
                    "times",
                )
    for name, val in zip(POOLS, resample(delta, cells), strict=True):
        need(
            all(match(stats["tests"][name][k], v) for k, v in val.items()),
            "test " + name,
        )


def test_archives(pre, z):
    need(integrity(pre)["graphs.json"] == DATA, "reference graphs")
    integrity(z)
    gs = json.loads(pre.read("graphs.json"))
    stats = json.loads(z.read("summary.json"))
    ledger = list(rows(z, "timings"))
    original = {
        (r["graph"], int(r["seed"]), r["arm"]): r
        for r in rows(pre, "timings")
        if int(r["k"]) == K and r["arm"] in ("heat3", "cyclic3")
    }
    need(
        len(gs) == 576 and len(ledger) == 10368 and len(original) == 3456,
        "full coverage",
    )
    cells = defaultdict(list)
    density = []
    m = np.zeros((576, 3), np.int64)
    values = {a: np.zeros_like(m) for a in PAID + ("heat3", "cyclic3", "start")}
    active, stopped = (np.zeros_like(m, dtype=bool) for _ in range(2))
    prev = pre.read("answers.bin")
    i = pos = 0
    with z.open("answers.bin") as bits:
        for gidx, (name, g) in enumerate(sorted(gs.items())):
            cells[g["n"], g["density"], g["wording"]].append(gidx)
            density.append(g["density"])
            n = K * g["n"]
            x, y = rebuild(name, g, K)
            for j, seed in enumerate(SEEDS):
                ref = {}
                for arm in ("heat3", "cyclic3"):
                    t = original[name, seed, arm]
                    start = int(t["offset_bytes"])
                    v = validate(t, x, y, n, name, K, prev[start : start + n // 8])
                    ref[arm] = values[arm][gidx, j] = v
                    if float(t["ready_ms"]) <= 500:
                        need(
                            ref.setdefault("start", t["decoded_warm"])
                            == t["decoded_warm"],
                            "initial",
                        )
                    for col, d in zip(
                        ("vertices", "edges", "offset", "scale", "stream"),
                        ("core_vertices", "core_edges", "offset", "scale", "stream"),
                        strict=True,
                    ):
                        need(ref.setdefault(col, t[d]) == t[d], "paired kernel")
                order = list(PAID)
                random.Random(key("E005-1.148", "order", name, seed)).shuffle(order)
                for a, arm in enumerate(order):
                    r = ledger[i]
                    i += 1
                    need(
                        (
                            r["graph"],
                            int(r["seed"]),
                            r["arm"],
                            int(r["position"]),
                            int(r["k"]),
                        )
                        == (name, seed, arm, a, K)
                        and int(r["offset_bytes"]) == pos,
                        "order",
                    )
                    need(all(r[k] == str(v) for k, v in ref.items()), "matching data")
                    ref["start"] = r["start"]
                    need(int(r["n"]) == n, "vertex count")
                    values[arm][gidx, j] = scored(r, bits.read(n // 8), x, y)
                    pos += n // 8
                    if r["status"] == "EXTERNAL_STOP":
                        stopped[gidx, j] = True
                values["start"][gidx, j] = int(ref["start"])
                active[gidx, j] = int(ref["vertices"]) > 0
                m[gidx, j] = len(x)
            if (gidx + 1) % 96 == 0:
                print("RECOUNT", gidx + 1, i, flush=True)
        need(i == len(ledger) and not bits.read(1), "unassigned records")
    need(
        len(cells) == 24 and all(len(t) == 24 for t in cells.values()),
        "balanced design",
    )
    need((active == active[:, :1]).all(), "core invariance")
    verify(stats, values, m, active, stopped, cells, np.array(density), ledger)
    print("CONFIRMED", len(gs), i, len(original), pos, len(POOLS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scale", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with ZipFile(args.scale) as prior, ZipFile(args.archive) as arch:
        test_archives(prior, arch)
