"""Descriptive sensitivity to simultaneous graph and expression resampling.

Compute all previously specified differences. Keep both sets of primary
analyses unchanged. The graph units, their draws, and all seeds in a graph
are shared by the two language libraries.
"""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from experiments.meaning_replication_v1 import audit as rep
from . import audit as scope
from .design import sealed, need, digest

SEED = 159162
REPS = 10000


def components(x, strata):
    """Exact variances under independent empirical draws of rows and columns."""
    x = np.asarray(x, dtype=float)
    n, s = x.shape
    r = np.zeros_like(x)
    indices = []
    for z, group in strata.items():
        rows = list(group)
        need(rows, "empty stratum")
        r[rows] = x[rows] - x[rows].mean(0)
        indices.extend(rows)
    need(sorted(indices) == list(range(n)), "partition")
    g = r.mean(1, keepdims=True)
    c = x.mean(0) - x.mean()
    return dict(
        graph=float((g**2).sum() / n**2),
        style=float((c**2).sum() / s**2),
        interaction=float(((r - g) ** 2).sum() / (n * s) ** 2),
    )


def summaries(values, strata, reported):
    """Use a shared sequence of draws for every contrast and both graph panels."""
    keys = list(values)
    m, n, s = np.shape(list(values.values()))
    need(set(keys) == set(reported) and n == 1152 and s in (24, 32), "paired units")
    x = np.stack(list(values.values()), axis=2)
    stats = {}
    for k, v in values.items():
        d = float(v.mean())
        need(abs(d - reported[k]["delta"]) < 1e-9, "published difference " + k)
        var = components(v, strata)
        stats[k] = dict(delta=d, variance=var, sd=sum(var.values()) ** 0.5)
    groups = np.array([strata[k] for k in sorted(strata)])
    need(groups.shape == (24, 48), "fixed stratum counts")
    # Separate streams make graph draws identical at different column counts.
    rg, rc = map(np.random.default_rng, np.random.SeedSequence(SEED).spawn(2))
    sim = np.empty((REPS, m))
    for start in range(0, REPS, 50):
        r = rg.integers(48, size=(50, 24, 48))
        ids = groups[np.arange(24)[:, None], r].reshape(50, n)
        weights = np.array([np.bincount(a, minlength=n) for a in ids])
        mean = (weights @ x.reshape(n, -1)).reshape(50, s, m) / n
        draw = rc.integers(s, size=(50, s))
        sim[start : start + 50] = mean[np.arange(50)[:, None], draw].mean(1)
    for j, k in enumerate(keys):
        sd = stats[k]["sd"]
        measured = float(sim[:, j].std(ddof=0))
        need(abs(measured - sd) <= 0.08 * sd + 1e-9, "standard deviation")
        stats[k].update(
            empirical_sd=measured,
            range95=np.quantile(sim[:, j], [0.025, 0.975]).tolist(),
        )
    return stats


def scores(h):
    # For each true pair and prediction pattern, keep one sum per graph.
    out = {
        k: np.empty((1152, 4))
        for k in ("early", "late", "adaptive", "sft", "raw", "sample", "split")
    }
    for t in range(4):
        a, b = divmod(t, 2)

        def pick(left, right, writer="fresh"):
            return h[writer][left][:, :, 0] + h[writer][right][:, :, 1]

        def both(stem, writer="fresh"):
            return pick(stem + str(a), stem + str(b), writer)

        zero = pick(("early0", "late01")[a], ("early0", "late01")[b])
        one = pick(("late10", "early1")[a], ("late10", "early1")[b])
        for k, mat in (
            ("early", both("early")),
            ("late", zero),
            ("adaptive", np.maximum(zero, one)),
            ("sft", both("early", "sft")),
            ("raw", both("raw")),
            ("sample", both("sample")),
            ("split", (both("split0") + both("split1")) * 0.5),
        ):
            out[k][:, t] = mat.sum(1)
    need(
        np.array_equal((out["early"] - out["adaptive"]).sum(0), [-289, 219, 0, -222]),
        "precomputed effects",
    )
    return out


def crossed(mat, bits, styles):
    # One entry is a graph by style mean in percentage points. The four
    # columns hold all possible predictions on a pair of opposite requests.
    pairs = bits.reshape(styles, -1, 2)
    codes = pairs[..., 0] * 2 + pairs[..., 1]
    counts = np.stack([np.bincount(row, minlength=4) for row in codes])
    need(np.all(counts.sum(1) == pairs.shape[1]), "cell size")
    return mat @ counts.T * (100 / (2 * 16 * pairs.shape[1]))


def create(words, replication, instructions=None):
    need(rep.sha(replication) == scope.PARENT, "parent")
    with ZipFile(replication) as z:
        rep.integrity(z)
        need(
            json.loads(z.read("parents.json")) == {"pbit_words.zip": rep.sha(words)},
            "words archive",
        )
        graphs = json.loads(z.read("settings.json"))
        refs = json.loads(z.read("optima.json"))
        strata = rep.certify(graphs, refs)
        h, _ = rep.records(z, graphs, refs)
        base = json.loads(z.read("summary.json"))
    with ZipFile(words) as z:
        bits, _ = rep.instructions(z)
    lookup = scores(h)
    early = lookup["early"]
    old = bits["factor4"].T
    full = crossed(early, old, 24)
    x = {
        k: full
        - (
            crossed(early, bits[k].T, 24)
            if k == "direct4"
            else crossed(lookup[k], old, 24)
        )
        for k in rep.TESTS
    }
    result = {
        "seed": SEED,
        "draws": REPS,
        "graphs": 1152,
        "sources": {"words": rep.sha(words), "replication": rep.sha(replication)},
        "words": summaries(x, strata, base["tests"]),
    }
    if instructions is None:
        return result
    with ZipFile(instructions) as z:
        _, bits = scope.readers(z)
        expected = json.loads(z.read("summary.json"))
    result["sources"]["scope"] = rep.sha(instructions)
    out = {k: crossed(early, b, 32) for k, b in bits.items()}
    main = bits["only_fresh"]
    diffs = {}
    for k in scope.TESTS:
        if k in bits:
            diffs[k] = out["only_" + k.split("_")[1]] - out[k]
        else:
            diffs[k] = out["only_fresh"] - crossed(lookup[k], main, 32)
    result["scope"] = summaries(diffs, strata, expected["tests"])
    parts = {}
    slope = (early - lookup["adaptive"]).sum(0)
    for k, b in bits.items():
        counts = np.bincount(b[:, 0] * 2 + b[:, 1], minlength=4)
        change = counts * slope * (100 / (2 * len(b) * 16 * 1152))
        parts[k] = dict(
            pairs=counts.tolist(), points=change.tolist(), sum=float(change.sum())
        )
    need(
        abs(parts["only_fresh"]["sum"] - result["scope"]["adaptive"]["delta"]) < 1e-10,
        "new direction accounting",
    )
    result["directions"] = parts
    return result


def main():
    p = argparse.ArgumentParser()
    for k in ("words", "replication", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--scope", type=Path)
    args = p.parse_args()
    res = create(args.words, args.replication, args.scope)
    print(
        "CROSSED", len(res["words"]), len(res.get("scope", {})), sealed(args.dest, res)
    )


if __name__ == "__main__":
    main()
