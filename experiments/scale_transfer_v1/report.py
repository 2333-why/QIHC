"""Score returned bit strings only after both workers' complete results are locked."""

import argparse
from pathlib import Path
import csv, io
from collections import defaultdict
import numpy as np

from experiments.scale_cut_v1.engines import restore, need, objective
from experiments.scale_cut_v1.study import seal
from qihc.experiment_runtime.storage import digest, load
from .study import cases, get_plan, inputs, verify_trial, OUT
from .timed import ARMS, BUDGETS, SEEDS, SPECIAL, MLP
from .graphs import SIZES


def exact_unweighted(d):
    """Enumerate binary cuts with one side fixed by complement symmetry."""
    n = d["n"]
    need(n <= 25, "size")
    nbr = [[] for _ in range(n)]
    for u, v, _ in d["edges"]:
        nbr[u].append(v)
        nbr[v].append(u)
    # score(a + 2^i) = score(a) + degree(i) - 2 * (# lower neighbors set).
    score = np.zeros(1 << (n - 1), dtype=np.int16)
    for i in range(n - 1):
        half = 1 << i
        target = score[half : 2 * half]
        target[:] = score[:half] + len(nbr[i])
        for j in nbr[i]:
            if j < i:
                target.reshape((-1, 2, 1 << j))[:, 1, :] -= 2
    return int(score.max())


def rows(study):
    root, c, p, h = get_plan(study)
    f = load(root / "frozen.json")
    need(
        f["plan"] == h
        and f["shards"]
        == {str(j): digest(root / f"done-{j}.json") for j in range(len(p["cores"]))},
        "frozen",
    )
    opt = {k: exact_unweighted(row) for k, row in c.items()} if study == "lift" else {}
    for j, core in enumerate(p["cores"]):
        pairs = cases(p, j)
        receipts = load(root / f"done-{j}.json")["items"]
        need(len(receipts) == len(pairs), "all tasks")
        for (i, s), rec in zip(pairs, receipts):
            n, e = inputs(p, c, i)
            first, table = verify_trial(root, h, i, s, core, rec, n, e)
            truth = e.copy()
            if study == "lift":
                truth[:, 2] = 1
            neg = int((truth[:, 2] < 0).sum())
            start = objective(restore(first["x"], n), truth)
            fixed = opt[i["template"]] * i["k"] if study == "lift" else ""
            for a, r in table.items():
                for key in ("search", "total", "sample", "sample_total"):
                    if key not in r:
                        continue
                    method = a + ("_sample" if key.startswith("sample") else "")
                    clock = "inclusive" if "total" in key else "solver"
                    for cap, y in zip(BUDGETS, r[key]):
                        x = restore(y["x"], n)
                        raw = objective(x, truth)
                        if i["k"] == 1 and study == "lift":
                            need(raw <= fixed, "impossible source cut")
                        offset = (
                            r["prep_ms"] + first["warm_ms"]
                            if clock == "inclusive"
                            else 0.0
                        )
                        yield dict(
                            template=i["template"],
                            factor=i["k"],
                            instance=i["id"],
                            n=n,
                            m=len(e),
                            negative=neg,
                            seed=s,
                            core=core,
                            method=method,
                            clock=clock,
                            cap_ms=cap,
                            initial=start,
                            model_value=y["v"],
                            cut=raw,
                            satisfied=raw + neg,
                            repeated_optimum=fixed,
                            updated=int(y["ms"] > 0),
                            proved_model=int(
                                r["certified"] and r["solve_ms"] + offset <= cap
                            ),
                            initial_ms=round(first["warm_ms"], 6),
                            setup_ms=round(r["prep_ms"], 6),
                            last_improvement_ms=round(y["ms"], 6),
                            run_ms=round(r["solve_ms"], 6),
                        )


def paired(x):
    x = np.asarray(x, dtype=np.float64)
    rnd = np.random.default_rng(17)
    means = x[rnd.integers(0, len(x), size=(5000, len(x)))].mean(axis=1)
    flips = (x * (rnd.integers(0, 2, size=(5000, len(x))) * 2 - 1)).mean(axis=1)
    p = (1 + int(np.count_nonzero(abs(flips) >= abs(x.mean()) - 1e-12))) / 5001.0
    return dict(
        mean=float(x.mean()),
        lo=float(np.percentile(means, 2.5)),
        hi=float(np.percentile(means, 97.5)),
        positive=int(sum(x > 1e-10)),
        tied=int(sum(abs(x) <= 1e-10)),
        negative=int(sum(x < -1e-10)),
        p=p,
    )


def adjust(tests):
    p = 0.0
    for i, r in enumerate(sorted(tests.values(), key=lambda u: u["p"])):
        p = max(p, min(1.0, r["p"] * (len(tests) - i)))
        r["holm"] = p


def reduce_group(block, study):
    # Oracle comparators choose by the independently scored request for each seed.
    by = defaultdict(dict)
    for r in block:
        key = (r["template"], r["seed"])
        need(r["method"] not in by[key], "duplicate result")
        by[key][r["method"]] = r
    keys = sorted(by)
    n = len(keys) // len(SEEDS)
    need(
        len(keys) == n * len(SEEDS) and n == (72 if study == "lift" else 71),
        "complete sample",
    )
    t = [by[k]["heat"] for k in keys]
    denom = np.array([v["m"] for v in t])
    scores = {
        a: np.array([by[k][a]["satisfied"] for k in keys])
        for a in (*ARMS, "heat_sample", "metro_sample")
    }
    scores["start"] = np.array([v["initial"] + v["negative"] for v in t])
    scores["general_best"] = np.maximum.reduce([scores[a] for a in MLP])
    scores["special_best"] = np.maximum.reduce([scores[a] for a in SPECIAL])
    if study == "lift":
        scores["repeat"] = np.array([v["repeated_optimum"] for v in t])
    stats = {}
    diff = {}
    for name, vec in scores.items():
        d = scores["heat"] - vec
        stats[name] = dict(
            quality=float(np.mean(100 * vec / denom)),
            heat_wins=int(sum(d > 0)),
            draws=int(sum(d == 0)),
            heat_losses=int(sum(d < 0)),
            improved=int(sum(vec > scores["start"])),
        )
        if name in ARMS:
            stats[name].update(
                proved=sum(by[k][name]["proved_model"] for k in keys),
                updated=sum(by[k][name]["updated"] for k in keys),
            )
        if study == "lift":
            stats[name].update(
                with_repeat=float(
                    np.mean(100 * np.maximum(vec, scores["repeat"]) / denom)
                ),
                beat_repeat=int(sum(vec > scores["repeat"])),
            )
        diff[name] = (100 * d / denom).reshape(n, len(SEEDS)).mean(axis=1)
    return stats, diff


def aggregate(data, study):
    summaries = {}
    contrasts = {}
    groups = defaultdict(list)
    for r in data:
        groups[(r["factor"], r["clock"], r["cap_ms"])].append(r)
    sizes = SIZES if study == "lift" else (1,)
    need(len(groups) == len(sizes) * 2 * len(BUDGETS), "factor coverage")
    for k in sizes:
        for clock in ("solver", "inclusive"):
            for cap in BUDGETS:
                stats, deltas = reduce_group(groups[(k, clock, cap)], study)
                summaries[f"{k}-{clock}-{cap}"] = stats
                if clock == "solver" and cap == BUDGETS[-1]:
                    contrasts[k] = deltas
    tests = {}
    if study == "lift":
        for comp in ("general_best", "special_best"):
            x = contrasts[512][comp]
            tests[comp] = paired(x)
            tests[comp + "_change"] = paired(x - contrasts[1][comp])
        adjust(tests)
    return dict(tests=tests, groups=summaries)


def save_table(path, data):
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    b = s.getvalue().encode()
    if path.exists():
        need(path.read_bytes() == b, "table already exists")
    else:
        with path.open("xb") as f:
            f.write(b)
    return digest(path)


def report(study):
    data = list(rows(study))
    out = aggregate(data, study)
    root = OUT[study]
    out.update(
        frozen=digest(root / "frozen.json"),
        table=save_table(root / "scores.csv", data),
        rows=len(data),
        source=digest(Path(__file__)),
    )
    print("REPORT", seal(root / "report.json", out))
    for k, v in out["tests"].items():
        print(k, v)
    print("dataset", out["table"], "rows", len(data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=list(OUT))
    report(p.parse_args().study)
