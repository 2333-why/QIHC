"""One immutable input snapshot, three separately resumable jobs."""

import os
from pathlib import Path
from contextlib import contextmanager
from experiments.pbit_dual_v1 import common as dual
from qihc.experiment_runtime.storage import digest, load, save

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(os.environ.get("QIHC_PAPER_RUN", dual.BASE / "results/E005-1.28-30_paper"))
MAN = BASE / "manifest.json"
DS = ("nlco", "dcp")
SEEDS = (17, 29, 43)
SOURCES = ("uniform", "sa", "pt", "pbit")
TRAIN = ("equal", "original", "noKL", *SOURCES)
REPEATS = tuple(f"{a}_{s}" for a in ("equal", "pbit") for s in SEEDS[1:])
FIT = TRAIN + REPEATS
M = {
    f"M{i:02}": a
    for i, a in enumerate(
        (
            "base",
            "base_prompt",
            "sft",
            "sft_prompt",
            "fresh",
            "fresh_prompt",
            "compile",
            "double",
            "legacy",
            "local",
            "oldF",
            "oldC",
        ),
        1,
    )
}
F = {
    f"F{i:02}": a
    for i, a in enumerate(
        (
            "fresh",
            "self",
            "compile",
            "double",
            "uniform",
            "sa",
            "pt",
            "shuffle",
            "assignment",
            "residual",
            "local",
            "pbit",
            "empty",
        ),
        1,
    )
}
T = {
    f"T{i:02}": a
    for i, a in enumerate(
        (
            "base",
            "sft",
            "solver_rl",
            "sdpo",
            "pvcd",
            "fit_equal",
            "fit_original",
            "fit_noKL",
            "fresh",
        ),
        1,
    )
}
T.update({"source_" + a: "fit_" + a for a in SOURCES})
T.update({a: "fit_" + a for a in REPEATS})
T.update(
    {
        "edit_" + a: ("local" if a == "fresh" else a + "_edit")
        for a in ("base", "sft", "fresh", *["fit_" + s for s in SOURCES])
    }
)
ARMS = {"128": M, "129": F, "130": T}


def run(n):
    return BASE / ("E005-1." + n[1:])


def pred(a, c, kind="pred"):
    return BASE / kind / a / c["dataset"] / (c["id"] + ".json")


def sources():
    return {
        p.name: digest(p)
        for p in Path(__file__).parent.glob("*.py")
        if p.stem in ("prepare", "sampling", "common")
    }


@contextmanager
def lock(p):
    import fcntl

    p.parent.mkdir(exist_ok=True, parents=True)
    with p.open("a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def once(out, fn):
    if out.exists():
        return
    with lock(out.with_suffix(".lock")):
        if not out.exists():
            save(out, fn())


def verify():
    m = load(MAN)
    if m["source"] != sources() or m["arms"] != ARMS:
        raise ValueError("Use pinned checkout")
    for p, h in m["files"].items():
        if digest(Path(p)) != h:
            raise ValueError("Input changed: " + p)
    return m
