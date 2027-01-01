"""Reconstruct lifted matchings, switched masks and all preassigned tests from two releases."""

from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import argparse
import csv
import hashlib
import io
import json

import numpy as np

from experiments.chain_scale_v1.audit import rebuild, key, need, SEEDS
from experiments.chain_witness_v1.audit import integrity, rows
from experiments.meaning_factor_v1.audit import examine, optimum, SYSTEMS, PANEL
from qihc.experiment_runtime.paired_audit import check_equal, recalculate


K = 8192
METHODS = ("sample", "order", "complete")


def answers(source):
    with ZipFile(source) as z:
        need(integrity(z)["graphs.json"] == PANEL, "panel")
        graphs = json.loads(z.read("graphs.json"))
        _, pairs = examine(z, graphs, json.loads(z.read("optima.json")))
        return graphs, pairs


def get_switch(name, g, k, h):
    remap = np.random.default_rng(key("shuffle", f"E005-1.145:{name}:{k}")).permutation(
        k * g["n"]
    )
    ix = remap.reshape(-1, k)
    y = np.zeros(len(remap), np.uint8)
    for j, ids in enumerate(ix):
        if h & (1 << j):
            y[ids] = 1
    return y


def validate_curve(entry, history):
    need(
        history.shape == (128, 3)
        and (np.diff(history, axis=0) >= 0).all()
        and (np.diff(history, axis=1) >= 0).all(),
        "nested records",
    )
    need(
        history[0, 0] >= entry["start"] >= entry["warm"] >= 0
        and history.max() <= entry["m"],
        "start",
    )
    for j, a in enumerate(METHODS):
        need(
            history[-1, j] == entry[a] and history[:, j].sum() == entry[a + "_sum"],
            "endpoints",
        )
    need(
        entry["scale"] in (1, 2)
        and 0 <= entry["vertices"] <= entry["n"]
        and 0 <= entry["edges"] <= entry["m"],
        "reduction",
    )
    if entry["vertices"] == 0:
        need(
            (2 * history == entry["offset"]).all()
            and entry["edges"] == entry["colors"] == entry["radius"] == 0,
            "no core",
        )
    else:
        need(entry["colors"] > 0 and entry["radius"] > 0, "positive core")


def decode(bits, n, entry, left, right):
    need(
        bits.tell() == entry["offset_bytes"] and n == entry["n"] and n % 8 == 0,
        "packing",
    )
    for a in METHODS:
        vector = np.unpackbits(
            np.frombuffer(bits.read(n // 8), np.uint8), bitorder="little"
        )
        need(
            len(vector) == n
            and np.count_nonzero(vector[left] != vector[right]) == entry[a],
            a,
        )
    return vector


def read_history(stream, name, seed):
    curve = np.zeros((128, 3), np.int64)
    for j in range(128):
        key, r, t, a, b, c = next(stream)
        need(name == key and int(r) == seed and int(t) == j + 1, "trace order")
        curve[j] = int(a), int(b), int(c)
    return curve


def geometry(name, g, pair):
    h = int(pair[0]["group"])
    cut = lambda i, j: ((h >> i) ^ (h >> j)) & 1
    crossing = [cut(i, j) for i, j in g["edges"]]
    b = sum(crossing)
    need(b % 2 == 1, "odd sign boundary")
    norm = int(pair[0]["optimum"])
    within = optimum(g["n"], [(u, v) for u, v in g["edges"] if not cut(u, v)])[0]
    left, right = rebuild(name, g, K)
    sw = get_switch(name, g, K, h)
    border = np.repeat(np.array(crossing, dtype=np.uint8), K)
    need(np.array_equal(sw[left] ^ sw[right], border), "fibre groups")
    bound = K * (2 * len(g["edges"]) - b)
    params = dict(
        k=K,
        group=h,
        n=g["n"] * K,
        m=len(left),
        b=b,
        small=norm,
        within=within,
        ignore2=bound,
        copy2=K * 2 * norm,
    )
    return left, right, sw, border, params


def grade(geom, pair, entry, display):
    left, right, sw, border, params = geom
    need(all(entry[k] == v for k, v in params.items()), "problem data")
    active = display[left] ^ display[right]
    need(
        np.count_nonzero(active * border) == entry["crossed_boundary"],
        "signed contribution",
    )
    possible = {}
    for t in (0, 1):
        for answer in (0, 1):
            switch = display ^ sw if answer else display
            observed = switch ^ sw if t else switch
            possible[t, answer] = int(
                np.count_nonzero(observed[left] != observed[right])
            )
            need(
                possible[t, answer] == entry["complete" if t == answer else "toggled"],
                "rescore",
            )
    need(possible[0, 0] + possible[1, 0] <= entry["ignore2"], "ignorance ceiling")
    for a in SYSTEMS:
        v = sum(possible[j, int(pair[j][a + "_bit"])] for j in (0, 1))
        need(v == entry[a + "_2"], "pair score " + a)


def traces(z, graphs, pairs):
    all_rows = []
    data = rows(z, "trials")
    with z.open("records.csv") as raw, z.open("answers.bin") as bits:
        stream = csv.reader(io.TextIOWrapper(raw, encoding="utf-8"))
        need(next(stream) == ["graph", "seed", "sweep", *METHODS], "columns")
        for i, (name, g) in enumerate(sorted(graphs.items())):
            context = geometry(name, g, pairs[name])
            for seed in SEEDS:
                r = next(data)
                need(r.pop("graph") == name, "graph order")
                entry = {k: int(v) for k, v in r.items()}
                need(
                    entry["seed"] == seed
                    and entry["stream"]
                    == (key("trial", "E005-1.145", name, K, seed) or 1),
                    "seed",
                )
                validate_curve(entry, read_history(stream, name, seed))
                answer = decode(bits, g["n"] * K, entry, *context[:2])
                grade(context, pairs[name], entry, answer)
                all_rows.append(entry)
            if (i + 1) % 96 == 0:
                print("PAIRS", i + 1, flush=True)
        need(
            bits.read(1) == b""
            and next(data, None) is None
            and next(stream, None) is None,
            "extra data",
        )
    return all_rows


def victories(d):
    worst = d.min(axis=1)
    wins = (d > 0).all(axis=1)
    return dict(
        wins=(d > 0).sum(),
        losses=(d < 0).sum(),
        ties=(d == 0).sum(),
        all_seeds=wins.sum(),
        any_seed=(d > 0).any(1).sum(),
        all_tied=(d == 0).all(1).sum(),
        nonnegative=(d >= 0).all(1).sum(),
        mean_edges=d.sum() / d.size,
        positive_median_minimum=np.median(worst[wins]) if wins.any() else None,
    )


def independent_summary(data, graphs):
    strata = defaultdict(list)
    for i, (_, g) in enumerate(sorted(graphs.items())):
        strata[g["n"], g["density"], g["wording"]].append(i)

    def get(f):
        return np.array([r[f] for r in data], np.int64).reshape(576, 3)

    m = get("m")
    points = {a: get(a) for a in (*METHODS, "warm", "start", "toggled")}
    points.update({a: get(a + "_2") / 2 for a in SYSTEMS})
    points["blind_bound"] = m - get("b") * (K // 2)
    points["copy"] = K * get("small")
    points["both"] = np.maximum(points["blind_bound"], points["copy"])
    a = points["factor4"]
    b = points["complete"]
    d = dict(
        blind=a - points["blind_bound"],
        copy=a - points["copy"],
        both=a - points["both"],
        meaning=a - points["direct4"],
        order=b - points["order"],
        integral=get("complete_sum") / 128 - get("order_sum") / 128,
    )
    extra = dict(
        three=np.minimum(d["both"], a - points["order"]),
        physical_over_copy=b - points["copy"],
        physical_over_both=b - points["both"],
        final_sample=b - points["sample"],
    )
    v = {k: 100 * x / m for k, x in d.items()}
    inside = K * (get("within") + get("b") / 2)
    sizes = {
        str(n * K): {k: x[get("n") == n * K].mean() for k, x in v.items()}
        for n in (15, 21, 27)
    }
    small = dict(
        known=np.mean(100 * points["copy"] / m),
        blind=np.mean(100 * inside / m),
        blind_upper=np.mean(100 * points["blind_bound"] / m),
        exact_tight=(inside == points["blind_bound"]).all(1).sum(),
    )
    return dict(
        graphs=576,
        templates=576,
        trials=len(data),
        sweeps=128 * len(data),
        totals={k: np.mean(100 * x / m) for k, x in points.items()},
        tests=recalculate(v, strata, 155),
        counts={k: victories(x) for k, x in {**d, **extra}.items()},
        sizes=sizes,
        small=small,
        empty=(get("vertices") == 0).all(1).sum(),
    )


def audit(factor, release):
    graphs, pairs = answers(factor)
    with ZipFile(release) as z:
        integrity(z)
        with factor.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        need(
            z.read("factor.sha256").decode("ascii") == sha + "  pbit_factor.zip\n",
            "wrong linked data",
        )
        data = traces(z, graphs, pairs)
        result = independent_summary(data, graphs)
        check_equal(result, json.loads(z.read("summary.json")), "joint")
        print(
            "VERIFIED",
            len(graphs),
            len(data),
            len(data) * 3,
            len(data) * 128,
            len(result["tests"]),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("factor", type=Path)
    p.add_argument("release", type=Path)
    args = p.parse_args()
    audit(args.factor, args.release)
