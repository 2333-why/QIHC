"""Utilities for retrospective paired replay, no training on evaluation data."""

from collections import defaultdict
from pathlib import Path
import os
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = (
    Path(os.environ.get("QIHC_BASE", "/inspire/hdd/global_user/czxs25210022/why"))
    / "results"
)
DEST = RESULTS / "E005-1.31-32_replay"


def version():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def contrast(cases, a, b):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if not len(cases) or diff.shape != (len(cases),):
        raise ValueError("incomplete pairs")
    groups = defaultdict(list)
    for c, x in zip(cases, diff):
        groups[c.get("template") or c["id"]].append(x)
    values = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(17)
    boot = []
    for _ in range(50):
        ix = rng.integers(len(groups), size=(100, len(groups)))
        boot.extend(values[ix].sum(1) / counts[ix].sum(1))
    return dict(
        delta_pp=round(100 * diff.mean(), 4),
        gained=int(sum(diff > 0)),
        lost=int(sum(diff < 0)),
        ci_pp=np.round(np.quantile(boot, [0.025, 0.975]) * 100, 4).tolist(),
    )
