"""Explain a fixed contrast by the two directions chosen for a request pair."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import json
import argparse

import numpy as np
from experiments.meaning_joint_v1 import audit as initial
from . import audit as repeat
from .design import sealed


def gap(a, b, d0, d1):
    """Twice the early-minus-oracle success difference on two requests."""
    return np.minimum(0, d0 + d1) if a == b else np.minimum(d0, d1)


def decompose(h, labels, expected):
    counts = Counter(zip(*labels, strict=True))
    initial.need(sum(counts.values()) == 576 and len(counts) == 4, "reader coverage")
    parts = {}
    total = Counter()
    for (a, b), weight in sorted(counts.items()):

        def score(t, d):
            pred = a if t == 0 else b
            name = f"early{d}" if d == pred else f"late{d}{pred}"
            return h[name][:, :, t].astype(np.int64)

        x, y = score(0, a), score(1, b)
        u, v = score(0, 1 - a), score(1, 1 - b)
        early = x + y
        fixed = score(0, 0) + score(1, 0)
        best = np.maximum(fixed, score(0, 1) + score(1, 1))
        exact = gap(a, b, x - u, y - v)
        initial.need(np.array_equal(exact, early - best), "identity")
        initial.need(
            np.array_equal(exact > 0, (a != b) & (x > u) & (y > v)), "strict win"
        )
        unit = 2 * early.size
        parts[f"{a}{b}"] = dict(
            pairs=weight,
            slots=unit,
            histogram=[int(np.count_nonzero(exact == i)) for i in (-2, -1, 0, 1)],
            full=int(early.sum()),
            late=int(fixed.sum()),
            adaptive=int(best.sum()),
            gap=100 * float(exact.sum()) / unit,
            contribution=100 * float(exact.sum()) * weight / (unit * 576),
        )
        for k in ("full", "late", "adaptive"):
            total[k] += parts[f"{a}{b}"][k] * weight
    initial.need(
        all(v == expected["totals"][k] for k, v in total.items()), "headline totals"
    )
    delta = sum(v["contribution"] for v in parts.values())
    initial.need(abs(delta - expected["tests"]["adaptive"]["delta"]) < 1e-10, "effect")
    return dict(patterns=parts, delta=delta)


def run(words, panel, dest, source=None):
    with ZipFile(words) as w:
        labels, _ = initial.instructions(w)
    with ZipFile(panel) as z:
        initial.integrity(z)
        gs = json.loads(z.read("settings.json"))
        parents = {"pbit_words.zip": initial.sha(words)}
        if source:
            parents["pbit_chain.zip"] = initial.sha(source)
            with ZipFile(source) as base:
                old = initial.original(base)
            hits = initial.hit_table(z, gs, old)
        else:
            proof = json.loads(z.read("optima.json"))
            repeat.certify(gs, proof)
            hits, _ = repeat.records(z, gs, proof)
        initial.need(json.loads(z.read("parents.json")) == parents, "sources")
        v = decompose(
            hits["fresh"], labels["factor4"], json.loads(z.read("summary.json"))
        )
    data = dict(source=initial.sha(panel), parents=parents, results=v)
    print("PATTERNS", len(gs), sealed(dest, data))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("words", "panel", "dest"):
        p.add_argument(arg, type=Path)
    p.add_argument("--source", type=Path)
    run(**vars(p.parse_args()))
