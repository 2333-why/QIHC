"""Precommitted graph/input design, one-time drawing and information bounds."""

import argparse
import math
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.meaning_policy_v1.audit import read, need, integrity
from qihc.experiment_runtime.storage import digest, worker_lock

N = 262144
M = 2 * N
GROUPS = 2048
COUNT = 576
PAIRS = 6144
SEEDS = (3911, 4001, 4091)
SWEEPS = 32
LANES = 8
ARMS = ("rule", "state", "full", "late")
LIMIT = 1 + LANES * (1 + SWEEPS * N)
PARENT = "52ea94bafcd6eaf26dabc02e07d313c13c7d3fb22442091de1ab6e5118dbd566"
ROOT = Path(os.environ.get("QIHC_BASE", ".")) / "results/E005-1.164_information"
COINS = Path(__file__).with_name("orientations.bin")
TRIAL = ROOT / COINS.name
SIZE = COUNT * GROUPS // 8


def draw():
    # Draw once, without inspecting scores. On restart never re-sample an existing file.
    with worker_lock(ROOT / "draw.lock"):
        if not TRIAL.exists():
            need(not COINS.exists(), "already published")
            with TRIAL.open("xb") as s:
                s.write(os.urandom(SIZE))
                s.flush()
                os.fsync(s.fileno())
        need(TRIAL.stat().st_size == SIZE, "interrupted draw")
        print("DESIGN", TRIAL.name, SIZE, digest(TRIAL))


def orientations(blob):
    need(len(blob) == SIZE, "assignment bytes")
    return np.unpackbits(np.frombuffer(blob, "u1"), bitorder="little").reshape(
        COUNT, GROUPS
    )


def candidates(index):
    # The unordered input pairs are independent of the later choice of member.
    r = np.random.default_rng([164, index, 1])
    return r.integers(PAIRS, size=GROUPS, dtype=np.int32)


def wiring(index, n=N, groups=GROUPS):
    """Two Hamiltonian cycles, split into four disjoint edge sets of degree one.

    Retain consecutive rows for each sign. The j-th group always corresponds to
    the j-th requested pair. All endpoints are in increasing order per row.
    """
    need(
        n >= 8 and n % 2 == 0 and groups % 4 == 0 and (2 * n) % groups == 0,
        "graph size",
    )
    rng = np.random.default_rng([164, index, 0])
    first = np.arange(n, dtype=np.int32)
    while True:
        second = rng.permutation(first)
        gap = np.abs(np.roll(second, 1) - second)
        if not np.any((gap == 1) | (gap == n - 1)):
            break
    labels = rng.permutation(first)
    out = np.empty((2 * n, 2), np.int32)
    for j, vertices in enumerate((first, second)):
        cycle = labels[vertices]
        nxt = np.roll(cycle, -1)
        for side in range(2):
            start = (2 * j + side) * (n // 2)
            ids = 2 * rng.permutation(n // 2) + side
            u, v = cycle[ids], nxt[ids]
            out[start : start + n // 2, 0] = np.minimum(u, v)
            out[start : start + n // 2, 1] = np.maximum(u, v)
    return out


def policy(path):
    """Return local state decisions indexed by pair and request member.

    The member chooses an already scored prompt. The resulting plan and state
    never depend on a graph or on the scoring key of that prompt.
    """
    need(digest(path) == PARENT, "policy evidence")
    with ZipFile(path) as z:
        integrity(z)
        local = {
            (r["id"], r["arm"]): r["state_at_one"]
            for r in read(z, "decisions")
            if r["tag"] == "fresh" and r["arm"] in ARMS[:3]
        }
        need(len(local) == 3072 * 3, "local predictions")
        pairs = np.full((PAIRS, 2, 3), -1, np.int8)
        seen = set()
        for r in read(z, "requests"):
            i, t = int(r["pair"]), int(r["truth"])
            need((i, t) not in seen, "pair")
            seen.add((i, t))
            pairs[i, t] = [int(local[r["p"], a] != local[r["q"], a]) for a in ARMS[:3]]
    need(len(seen) == 2 * PAIRS and pairs.min() >= 0, "missing")
    return pairs


def known_bits(mean, limit=LIMIT, groups=GROUPS, count=COUNT):
    """Pointwise lower confidence bound for the single prespecified early reader."""
    need(0 <= mean <= 1 and limit > 0 and count > 0 and groups > 0, "inputs")
    base = 11 / 16
    null = base + math.sqrt(math.log(limit) / (2 * groups))
    deduction = math.sqrt(math.log(20) / (2 * count))
    low = max(0.0, mean - deduction)
    bits = max(
        0.0, (2 * groups * max(0.0, low - base) ** 2 - math.log(limit)) / math.log(2)
    )
    return dict(
        baseline=base,
        records=limit,
        upper=null,
        lower=low,
        deduction=deduction,
        margin=low - null,
        passed=bool(low > null),
        bits=bits,
        minimum=math.ceil(bits),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["draw"])
    parser.parse_args()
    draw()
