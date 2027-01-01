"""From the three public tables, check every full answer and every integer bound."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
import itertools
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from experiments.chain_scale_v1.audit import rebuild, key, need, KS, SEEDS, ARMS, DATA
from .certificate import independent

TAGS = ("fresh", "sft", "replay", "equal")
TARGETS = tuple((t, m) for t in TAGS for m in (ARMS if t == "fresh" else ("heat3",)))
COMPARE = dict(
    training="sft_heat3",
    augmentation="replay_heat3",
    weighting="equal_heat3",
    reduction="fresh_heat0",
    baseline="fresh_cyclic0",
    matched="fresh_cyclic3",
)


def integrity(z):
    checks = {s[66:]: s[:64] for s in z.read("SHA256SUMS").decode("ascii").splitlines()}
    need(
        set(z.namelist()) == set(checks) | {"SHA256SUMS"}
        and len(z.namelist()) == len(checks) + 1,
        "file set",
    )
    for name, h in checks.items():
        sha = hashlib.sha256()
        with z.open(name) as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(block)
        need(sha.hexdigest() == h, "digest " + name)
    return checks


def rows(z, stem):
    return csv.DictReader(StringIO(z.read(stem + ".csv").decode("utf-8")))


def signed(r, g):
    model = json.loads(r["program"])
    n = g["n"]
    if not model:
        need(int(r["usable"]) == 0, "invalid parse")
        return None, None
    obj = model["objective"]
    q = obj["quadratic"]
    usable = (
        not model["logic"]
        and not model["constraints"]
        and [(v["name"], v["lower"], v["upper"]) for v in model["variables"]]
        == [(f"x{i}", 0, 1) for i in range(n)]
        and sum(i != j and v != 0 for i, j, v in q) < n * (n - 1) // 2
    )
    need(usable == int(r["usable"]), "eligibility")
    if not usable:
        return None, None
    orient = 1 if obj["sense"] == "max" else -1
    b = [orient * l for l in obj["linear"]]
    pairs = Counter()
    for i, j, c in q:
        if i == j:
            b[i] += orient * c
        else:
            pairs[min(i, j), max(i, j)] += orient * c
    t = [(i, j, w) for (i, j), w in sorted(pairs.items()) if w]
    raw = (b, t)
    if not q or any(i == j for i, j, v in q):
        return raw, raw
    # Reconstruct the complement average in twice the original units.
    sums = [sum(c for i, j, c in t if u == i or u == j) for u in range(n)]
    divisor = 1 if any(x % 2 for x in sums) else 2
    fixed = ([-v // divisor for v in sums], [(i, j, 2 * c // divisor) for i, j, c in t])
    return raw, fixed


def route(a, g):
    if not a:
        return "invalid", None
    b, t = a
    if any(
        2 * v + sum(c for i, j, c in t if u == i or u == j) for u, v in enumerate(b)
    ):
        return "invalid", None
    if not t:
        return "constant", []
    d = math.gcd(*(v for i, j, v in t))
    graph = [[i, j, -v // d] for i, j, v in t]
    if graph == [[i, j, 1] for i, j in g["edges"]]:
        return "original", graph
    return hashlib.sha256(json.dumps(graph).encode()).hexdigest(), graph


def deltas(a):
    if not a:
        return {}
    b, t = a
    out = {}
    for i, h in enumerate(b):
        vals = [c for u, v, c in t if i in (u, v)]
        if len(vals) == 3:
            d, e, f = vals

            def pos(x):
                return max(x, 0)

            out[str(i)] = (
                pos(h + d + e + f)
                - sum(pos(h + x + y) for x, y in itertools.combinations(vals, 2))
                + sum(pos(h + x) for x in vals)
                - pos(h)
            )
    return out


def programs(w, graphs, stars):
    texts = {r["graph"]: r["question"] for r in rows(w, "graphs")}
    paths = {}
    calls = defaultdict(Counter)
    for r in rows(w, "programs"):
        name, t = r["graph"], r["writer"]
        if t == "compiler":
            continue
        need(
            t in TAGS and (name, t) not in paths and "for side labels." in texts[name],
            "input",
        )
        g = graphs[name]
        (payload,) = (
            json.loads(l) for l in texts[name].splitlines() if l.startswith("{")
        )
        need(payload["undirected edges"] == g["edges"], "original edges")
        raw, a = signed(r, g)
        label, weights = paths[name, t] = route(a, g)
        ctr = calls[t]
        ctr["new" if len(label) == 64 else label] += 1
        for part, target in (("before", raw), ("after", a)):
            d = deltas(target)
            need(d == stars[name]["changes"][t][part], "third-order term")
            if part == "after" and weights is not None:
                need(not any(d.values()), "obstruction")
            ctr[part, "eligible"] += len(d)
            ctr[part, "templates"] += int(any(d.values()))
            ctr[part, "nonzero"] += sum(v != 0 for v in d.values())
        if t in ("fresh", "sft"):
            independent(
                raw if t == "fresh" else a,
                g["edges"],
                stars[name]["bounds"]["draft" if t == "fresh" else "sft"],
            )
    need(len(paths) == len(graphs) * 4, "writers")
    summary = {}
    for tag, stats in calls.items():
        numbers = {k: v for k, v in stats.items() if type(k) is str}
        for part in ("before", "after"):
            numbers[part] = {
                k: stats[part, k] for k in ("eligible", "templates", "nonzero")
            }
        summary[tag] = numbers
    return paths, summary


def recount(bits, pos, n, x, y):
    need(pos >= 0 and pos + n // 8 <= len(bits), "payload")
    a = np.unpackbits(
        np.frombuffer(bits, offset=pos, count=n // 8, dtype=np.uint8), bitorder="little"
    )
    return a, int((a[x] ^ a[y]).sum())


def verify_ledger(pre, pack, graphs, paths, summary):
    original = {
        (r["graph"], int(r["k"]), int(r["seed"]), r["arm"]): r
        for r in rows(pre, "timings")
    }
    extra = {
        (r["graph"], int(r["k"]), int(r["seed"]), r["source"], r["arm"]): r
        for r in rows(pack, "additional")
    }
    need(
        len(original) == 20736
        and len(extra) == summary["additional"] == len(list(rows(pack, "additional"))),
        "timings",
    )
    answers = pre.read("answers.bin")
    data = pack.read("additional.bin")
    returned = {
        (r["graph"], int(r["k"]), int(r["seed"]), r["writer"], r["arm"]): r
        for r in rows(pack, "returns")
    }
    need(
        len(returned)
        == len(list(rows(pack, "returns")))
        == 31104
        == summary["returns"],
        "full coverage",
    )
    checked = {}
    bytes_at = 0
    reuse = 0
    for idx, (name, g) in enumerate(sorted(graphs.items())):
        for k in KS:
            n = k * g["n"]
            x, y = rebuild(name, g, k)
            predicted = {}
            cache = {}
            for z in SEEDS:
                for t, m in TARGETS:
                    label, weights = paths[name, t]
                    r = returned[name, k, z, t, m]
                    need(
                        r["source"] == label and int(r["edges"]) == len(x),
                        "original graph",
                    )
                    use = name, k, z, label, m
                    if label == "original":
                        reuse += 1
                    if use not in cache:
                        if label in ("constant", "invalid"):
                            c, p = 0, 0
                        elif label == "original":
                            row = original[name, k, z, m]
                            _, c = recount(answers, int(row["offset_bytes"]), n, x, y)
                            p = c
                            need(
                                int(row["value"]) == p
                                and 0 <= float(row["last_ms"]) <= 500,
                                "reused result",
                            )
                        else:
                            row = extra[use]
                            pos = int(row["offset_bytes"])
                            need(pos == bytes_at and int(row["n"]) == n, "offset")
                            bytes_at += n // 8
                            need(
                                0 <= float(row["last_ms"]) <= 500
                                and int(row["stream"])
                                == (key("trial", "E005-1.145", name, k, z) or 1),
                                "budget",
                            )
                            a, c = recount(data, pos, n, x, y)
                            if label not in predicted:
                                u, v = rebuild(name, g, k, [q[:2] for q in weights])
                                predicted[label] = (
                                    u,
                                    v,
                                    np.repeat([q[-1] for q in weights], k).astype(
                                        np.int64
                                    ),
                                )
                            u, v, w = predicted[label]
                            p = int(np.sum(w * (a[u] ^ a[v])))
                            need(
                                int(row["value"]) == p
                                and p >= int(row["decoded_warm"]),
                                "predicted score",
                            )
                            checked[use] = True
                        cache[use] = c, p
                    need(
                        cache[use] == (int(r["cut"]), int(r["predicted"])),
                        "rescored decision",
                    )
            if k == KS[-1] and (idx + 1) % 96 == 0:
                print("REBUILT", idx + 1, len(checked), flush=True)
    need(
        len(data) == bytes_at
        and set(checked) == set(extra)
        and reuse == summary["reused"],
        "assignment set",
    )
    return returned


def statistics(graphs, returned, stars, rep):
    ids = sorted(graphs)
    cells = defaultdict(list)
    for i, name in enumerate(ids):
        g = graphs[name]
        cells[g["n"], g["density"], g["wording"]].append(i)
    need(len(cells) == 24 and set(map(len, cells.values())) == {24}, "strata")
    for k in KS:
        rates = {}
        for t, m in TARGETS:
            col = t + "_" + m
            cuts = np.array(
                [
                    [int(returned[name, k, z, t, m]["cut"]) for z in SEEDS]
                    for name in ids
                ]
            )
            edges = np.asarray([len(graphs[name]["edges"]) * k for name in ids])
            q = rates[col] = 100.0 * cuts / edges[:, None]
            keep = np.array(
                [
                    returned[name, k, SEEDS[0], t, m]["source"] != "invalid"
                    for name in ids
                ]
            )
            true = rep["quality"][str(k)][col]
            need(
                abs(q.mean() - true["percent"]) < 1e-10 and sum(keep) == true["valid"],
                "overall",
            )
            need(
                (not keep.any() and true["conditional"] is None)
                or abs(q[keep].mean() - true["conditional"]) < 1e-10,
                "conditional",
            )
            if col == "fresh_heat3":
                proven = []
                section = rep["bounds"][str(k)]
                for role in ("draft", "sft"):
                    bounds = [stars[name]["bounds"][role] for name in ids]
                    top = np.asarray([b["upper"] * k for b in bounds])
                    beats = cuts.astype(np.int64) * 1000000 > top[:, None]
                    all_seeds = np.min(beats, axis=1)
                    proven.append(all_seeds)
                    check = dict(
                        templates=sum(all_seeds),
                        at_least_one=sum(beats.any(1)),
                        seeds=beats.sum(),
                        nontrivial=sum(top < edges.astype(np.int64) * 1000000),
                        fallback=sum("reason" in b for b in bounds),
                    )
                    need(check == section[role], "certificate count")
                need(
                    sum(proven[0] & proven[1]) == section["both"]
                    and sum(proven[0] | proven[1]) == section["either"],
                    "overlap",
                )
    need(k == 4096, "primary size")
    diffs = np.stack(
        [rates["fresh_heat3"] - rates[m] for m in COMPARE.values()], axis=-1
    )
    d = diffs.mean(axis=1)
    rng = np.random.default_rng(146)
    groups = np.array([cells[c] for c in sorted(cells)])
    boot = []
    for _ in range(200):
        a = rng.integers(24, size=(50, 24, 24))
        chosen = np.take_along_axis(groups[None], a, axis=2)
        boot.append(d[chosen.reshape(50, -1)].mean(1))
    ci = np.quantile(np.vstack(boot), [0.025, 0.975], axis=0)
    ext = np.ones(6)
    for _ in range(200):
        signs = 2 * rng.integers(2, size=(50, len(ids))) - 1
        ext += (abs(signs @ d) >= abs(d.sum(0)) - 1e-11).sum(0)
    p = ext / 10001
    adj = np.zeros_like(p)
    order = np.argsort(p)
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(6, 0, -1)))
    for j, test in enumerate(COMPARE):
        r = rep["tests"][test]
        metrics = dict(
            delta=d[:, j].mean(),
            p=p[j],
            holm=adj[j],
            ci=ci[:, j],
            trials=diffs[:, :, j].size,
            wins=(diffs[:, :, j] > 1e-11).sum(),
            losses=(diffs[:, :, j] < -1e-11).sum(),
            graphs_won=(d[:, j] > 1e-11).sum(),
            graphs_lost=(d[:, j] < -1e-11).sum(),
        )
        need(
            all(np.allclose(v, r[k], rtol=0, atol=1e-10) for k, v in metrics.items()),
            "statistic " + test,
        )


def main(writers, scale, witness):
    with ZipFile(writers) as w, ZipFile(scale) as prior, ZipFile(witness) as release:
        integrity(w)
        need(integrity(prior)["graphs.json"] == DATA, "graphs")
        integrity(release)
        graphs = json.loads(prior.read("graphs.json"))
        stars = json.loads(release.read("certificates.json"))
        rep = json.loads(release.read("summary.json"))
        need(
            len(graphs) == 576 == rep["templates"] and set(graphs) == set(stars),
            "templates",
        )
        paths, counts = programs(w, graphs, stars)
        need(counts == rep["routes"], "projection audit")
        ledger = verify_ledger(prior, release, graphs, paths, rep)
        statistics(graphs, ledger, stars, rep)
        print("CONFIRMED", len(graphs), len(ledger), len(stars) * 2, len(COMPARE))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("writers", "scale", "witness"):
        p.add_argument(name, type=Path)
    main(**vars(p.parse_args()))
