"""Secondary, paired size effects on the fixed E005-1.161 measurement archive."""

from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from zipfile import ZipFile
import argparse
import json

import numpy as np
from qihc.experiment_runtime.paired_audit import check_equal, recalculate
from experiments.chain_scale_v1.report import paired
from experiments.blind_transfer_v1.replay import sealed
from .audit import ARMS, PAIRS, SEEDS, SCALES, need, rows

ARCHIVE = "3e89493a3ab44bcdc2382137999cc41869ca1a0dcbcfe4dcdbdce223ae24696b"
SEED = 16101


def interaction(delta_small, delta_large, ontime, useful):
    need(
        delta_small.shape == delta_large.shape == ontime.shape == useful.shape, "extent"
    )
    out = {}
    for title, mask in (
        ("all", np.ones_like(ontime)),
        ("timely", ontime),
        ("active", useful),
    ):
        keep = mask.all(axis=1)
        size = int(keep.sum())
        x, y = delta_small[keep], delta_large[keep]
        out[title] = dict(
            n=size,
            small=float(x.mean()) if size else None,
            large=float(y.mean()) if size else None,
            change=float((y - x).mean()) if size else None,
        )
    return out


def effects(gs, timing, summary):
    keys = sorted(gs)
    cells = [tuple(gs[k][z] for z in ("n", "density", "wording")) for k in keys]
    strata = defaultdict(list)
    for i, c in enumerate(cells):
        strata[c].append(i)
    need(len(strata) == 24 and {len(x) for x in strata.values()} == {48}, "strata")
    shape = (len(ARMS), len(SCALES), len(keys), len(SEEDS))
    score = np.full(shape, np.nan)
    timely = np.zeros(shape, dtype=bool)
    valid = timely.copy()
    pos = {k: i for i, k in enumerate(keys)}
    for row in timing:
        g, k, s, a = row["graph"], int(row["k"]), int(row["seed"]), row["arm"]
        idx = (ARMS.index(a), SCALES.index(k), pos[g], SEEDS.index(s))
        need(np.isnan(score[idx]), "repeat")
        edges = len(gs[g]["edges"]) * k
        need(int(row["m"]) == edges and float(row["budget"]) == 500, "budget")
        score[idx] = int(row["value"]) / edges * 100
        timely[idx] = float(row["elapsed_ms"]) <= 500
        core = int(row["core_vertices"])
        valid[idx] = 0 < float(row["last_ms"]) <= 500 and (
            core == 0 or int(row["visits"]) >= 8 * core
        )
    need(np.isfinite(score).all(), "coverage")
    extra, diffs = {}, {}
    for name, a, b in PAIRS:
        changes = score[a] - score[b]
        for k, d in zip(SCALES, changes, strict=True):
            check_equal(
                float(d.mean()), summary["tests"][f"{k}_{name}"]["delta"], "source"
            )
        extra[name] = interaction(
            *changes, (timely[a] & timely[b]).all(0), (valid[a] & valid[b]).all(0)
        )
        diffs[name] = changes[1] - changes[0]
    tests = paired(
        cells, list(diffs.values()), names=list(diffs), seed=SEED, draws=10000
    )
    check_equal(recalculate(diffs, strata, SEED), tests, "paired changes")
    for k, v in tests.items():
        check_equal(v["delta"], extra[k]["all"]["change"], "difference")
    return dict(
        archive=ARCHIVE, analysis="post hoc", seed=SEED, tests=tests, groups=extra
    )


def main(path, dest):
    with path.open("rb") as f:
        need(file_digest(f, "sha256").hexdigest() == ARCHIVE, "archive")
    with ZipFile(path) as z:
        gs = json.loads(z.read("graphs.json"))
        summary = json.loads(z.read("summary.json"))
        result = effects(gs, rows(z, "timings"), summary)
    print("PAIRED", len(result["tests"]), sealed(dest, result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    main(args.archive, args.out)
