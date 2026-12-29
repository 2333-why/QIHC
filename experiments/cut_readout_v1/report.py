"""Graph-level paired summaries, both signed and positive-only graphs retained."""

from collections import defaultdict
import numpy as np
from qihc.experiment_runtime.storage import digest, load, value_digest
from experiments.contract_feedback_v1.archive import require
from experiments.blind_transfer_v1.replay import sealed
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .data import SEEDS, INDEX, graph
from .run import path, root, direct, binding

PAIRS = {
    79: [("heat", a) for a in ("sampled", "greedy", "coin", "matched")],
    80: [("heat", a) for a in ("legacy", "sampled", "greedy")]
    + [("heat_cut", "heat"), ("heat_cut", "heat_alt")],
}


def compare(case, score, k, b):
    diff = score[k] - score[b]
    main = paired(case, diff.mean(1))
    wins = int((diff > 0).sum())
    losses = int((diff < 0).sum())
    return dict(
        **main,
        wins=wins,
        losses=losses,
        ties=int(diff.size) - wins - losses,
        deltas_by_seed=diff.mean(0).tolist(),
    )


def report(n):
    f = root(n) / "frozen.json"
    b = binding(n)
    lock = load(f)
    require(
        lock["binding"] == b and len(lock["hashes"]) == len(INDEX) * len(SEEDS),
        "binding",
    )
    info = []
    summaries = defaultdict(list)
    times = defaultdict(list)
    sizes = defaultdict(list)
    traces = []
    widths = []
    for name in INDEX:
        a = graph(name)
        neg = int(np.count_nonzero(a.data < 0) // 2)
        m = a.nnz // 2
        values = defaultdict(list)
        for s in SEEDS:
            p = path(n, name, s)
            require(digest(p) == lock["hashes"][p.name], "record")
            d = load(p)
            require(
                d["task"]
                == dict(name=name, s=s, rev=value_digest(b), file=INDEX[name][0]),
                "task",
            )
            for k, v in d["data"].items():
                cut = direct(a, v)
                require(0 <= cut + neg <= m, "range")
                values[k].append(cut)
            for k, v in d["seconds"].items():
                times[k].append(v)
            for k, r in d["region"].items():
                sizes[k].append(
                    [r["first"], r["second"], r["alt_sweeps"], r["changes"]]
                )
            widths.append(sum(d["widths"]))
            traces.append(d["trace"])
        for k, v in values.items():
            require(len(v) == len(SEEDS), "completeness")
            summaries[k].append((np.asarray(v) + neg) / m)
        info.append(
            dict(id=name, vertices=a.shape[0], edges=m, negative=neg, cuts=values)
        )
    scores = {k: np.asarray(v) for k, v in summaries.items()}
    require(all(v.shape == (71, 5) for v in scores.values()), "counts")
    tests = {a + "-" + c: compare(info, scores, a, c) for a, c in PAIRS[n]}
    holm(list(tests.values()))
    signed = np.array([r["negative"] > 0 for r in info])
    rates = {
        k: dict(
            mean=float(v.mean()),
            signed=float(v[signed].mean()),
            positive=float(v[~signed].mean()),
            per_seed=v.mean(0).tolist(),
        )
        for k, v in scores.items()
    }
    elapsed = {
        k: dict(
            median=float(np.median(v)),
            sum=float(np.sum(v)),
            p90=float(np.quantile(v, 0.90)),
        )
        for k, v in times.items()
    }
    regions = {k: np.average(v, axis=0).tolist() for k, v in sizes.items()}
    z = np.asarray(traces)
    require(z.shape == (355, 37, 3) and float(z[:, :, 2].min()) >= 0, "prefix")
    calibration = dict(
        steps=z.mean(axis=0).tolist(),
        realized=float(z[:, :, 0].sum()),
        expected=float(z[:, :, 1].sum()),
        denominator=16 * sum(widths),
        total_updates=sum(widths),
    )
    evidence = sealed(root(n) / "per_graph.json", info)
    result = dict(
        revision=b,
        source=digest(f),
        per_graph=evidence,
        tests=tests,
        rates=rates,
        timing="seconds per graph and seed, masks timed separately",
        seconds=elapsed,
        regions=regions,
        calibration=calibration,
        n_graphs=len(info),
        runs=len(widths),
    )
    p = root(n) / "report.json"
    sha = sealed(p, result)
    print("VERIFIED", n, len(info), len(widths), sha)
    print({k: round(100 * v["mean"], 4) for k, v in rates.items()})
    for k, v in tests.items():
        print(
            k,
            round(v["delta"] * 100, 4),
            np.round(np.asarray(v["ci95"]) * 100, 4),
            round(v["holm"], 5),
            v["wins"],
            v["losses"],
        )
