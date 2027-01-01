"""Descriptive trajectory differences from the validated release, all 128 sweeps."""

import argparse
import csv
import hashlib
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def summarize(path):
    with ZipFile(path) as z:

        def rows(key):
            with z.open(key + ".csv") as f:
                yield from csv.DictReader(TextIOWrapper(f, encoding="utf8"))

        scores = np.empty((1728, 128, 3), np.int64)
        edges = np.empty(1728, np.int64)
        it = iter(rows("records"))
        seen = set()
        for i, r in enumerate(rows("trials")):
            seen.add((r["graph"], r["seed"]))
            edges[i] = int(r["m"])
            for j in range(128):
                a = next(it)
                if (r["graph"], r["seed"], j + 1) != (
                    a["graph"],
                    a["seed"],
                    int(a["sweep"]),
                ):
                    raise ValueError("order")
                for k, method in enumerate(("sample", "order", "complete")):
                    scores[i, j, k] = int(a[method])
                    if j == 127 and (
                        scores[i, j, k] != int(r[method])
                        or scores[i, :, k].sum() != int(r[method + "_sum"])
                    ):
                        raise ValueError("aggregate")
        if (
            len(seen) != 1728
            or next(it, None) is not None
            or (np.diff(scores, axis=1) < 0).any()
        ):
            raise ValueError("trials")
        results = json.loads(z.read("summary.json"))
    x = scores[:, :, 2] - scores[:, :, 1]
    y = scores[:, :, 2] - scores[:, :, 0]
    if x.min() < 0 or (y - x).min() < 0:
        raise ValueError("order")
    rates = 100 * x / edges[:, None]
    if abs(rates.mean() - results["tests"]["integral"]["delta"]) > 1e-10:
        raise ValueError("mean")
    return dict(
        trials=len(x),
        steps=x.shape[1],
        order_points=rates.mean(0).tolist(),
        order_wins=(x > 0).sum(0).tolist(),
        order_edges=x.mean(0).tolist(),
        sample_points=(100 * y / edges[:, None]).mean(0).tolist(),
        sample_wins=(y > 0).sum(0).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    with a.archive.open("rb") as f:
        report = dict(
            archive=hashlib.file_digest(f, "sha256").hexdigest(),
            results=summarize(a.archive),
        )
    if a.dest.exists():
        if json.loads(a.dest.read_text()) != report:
            raise ValueError("prior result")
    else:
        a.dest.write_text(json.dumps(report, allow_nan=False), encoding="utf8")
    print("VERIFIED", report["results"]["steps"])
