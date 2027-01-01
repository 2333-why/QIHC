"""Fix all numerical returns before reading either model's semantic decisions."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import argparse
import ctypes as c
import hashlib
import platform
import struct
import zlib

import numpy as np

from experiments.chain_scale_v1 import study as lift
from experiments.scale_cut_v1.engines import verify_edges
from . import design as d, build
from .design import (
    ROOT,
    N,
    SEEDS,
    K,
    SWEEPS,
    need,
    digest,
    value_digest,
    sealed,
    worker_lock,
)

META = "cc8c639f83fe4e52fbc8ec2c3df9c80062938f5cdc082ae1cc4bcfc8d9c9a0fa"
PLAN = ROOT / "plan.json"
CACHE = ROOT / "records"
FROZEN = ROOT / "frozen.json"
LOGICAL = ("positive", "signed", "mean")
GOALS = ("same", "opposite")
OBS = ("sample", "complete")


def plan():
    need(digest(d.LOCK) == META, "server manifest")
    _, gs, ports, _ = d.inputs()
    p = dict(
        panel=META,
        build=build.check(),
        code=digest(Path(__file__)),
        lift=digest(Path(lift.__file__)),
        size=K,
        seeds=list(SEEDS),
        sweeps=SWEEPS,
        lanes=8,
        goals=list(GOALS),
        trajectories=list(LOGICAL),
        outputs=list(OBS),
        numpy=np.__version__,
        python=platform.python_version(),
    )
    return p, gs, ports


def signed(name, g, port):
    mark = set(port["changed"])
    edges = [(u, v, 1 - 2 * (i in mark)) for i, (u, v) in enumerate(g["edges"])]
    a = lift.instantiate(name, g["n"], edges, K)
    n = K * g["n"]
    verify_edges(n, a)
    need(int((a[:, 2] < 0).sum()) == len(mark) * K, "marks")
    return n, a


@lru_cache(None)
def native():
    build.check()
    h = c.CDLL(str(build.LIB))
    i, p = c.c_int, c.c_void_p
    h.routes.argtypes = [i, i, p, i, c.c_uint, i, i, p, p, p]
    h.routes.restype = i
    return h


def events(values, neg):
    # step -1 stands for the available all-zero vector. Order ties by step then lane.
    need(values.shape[1:] == (2, 2, 8) and neg >= 0, "log")
    loc = np.zeros((2, 2, 2, 2), np.int32)
    best = np.zeros((2, 2, 2), np.int32)
    for t, v, l in np.ndindex(2, 2, 2):
        x = values[:, t, v, 4 * l : 4 * l + 4]
        b, j = np.unravel_index(np.argmax(x), x.shape)
        fallback = neg * t
        if x[b, j] <= fallback:
            best[t, v, l] = fallback
            loc[t, v, l] = (-1, -1)
        else:
            best[t, v, l] = x[b, j]
            loc[t, v, l] = (b, 4 * l + j)
    return best, loc


def run_arm(n, e, mode, seed, sweeps):
    need(
        0 <= mode <= 2
        and 0 < seed < 2**31
        and 2 <= sweeps <= 512
        and n <= 500000
        and len(e) < 2000000,
        "dimensions",
    )
    radius = int(np.bincount(e[:, :2].ravel()).max())
    need(radius <= 40 and (np.abs(e[:, 2]) == 1).all(), "graph class")
    cap = 1 + sweeps * (radius + 1)
    table = np.zeros((cap, 2, 2, 8), np.int32)
    key = (n, len(e), e.ctypes.data, mode, seed, sweeps, cap, table.ctypes.data)
    length = native().routes(*key, None, None)
    need(1 < length <= cap and (length - 1) % sweeps == 0, "parallel")
    observations = table[:length]
    _, loc = events(observations, int((e[:, 2] < 0).sum()))
    vectors = np.full((2, 2, 2, n), 255, np.uint8)
    need(
        native().routes(*key, loc.ctypes.data, vectors.ctypes.data) == length,
        "per-block replay",
    )
    need(vectors.max() <= 1, "vector")
    return observations.copy(), np.packbits(vectors, axis=-1, bitorder="little")


def validate(n, e, values, packed, sweeps=SWEEPS):
    point = (n + 7) // 8
    need(
        values.ndim == 5
        and values.dtype == np.int32
        and values.shape[0] == 3
        and values.shape[2:] == (2, 2, 8)
        and 2 <= (values.shape[1] - 1) // sweeps <= 41
        and (values.shape[1] - 1) % sweeps == 0,
        "dimensions",
    )
    need(
        values.min() >= 0
        and values.max() <= len(e)
        and (
            values[:, 1:, :, 1, :]
            >= np.maximum(values[:, :-1, :, 0, :], values[:, 1:, :, 0, :])
        ).all(),
        "best conditional completion",
    )
    need(
        (values[:, 0] == values[0, 0]).all()
        and (values[:, 0, :, 0] == values[:, 0, :, 1]).all(),
        "common starts",
    )
    need(packed.shape == (3, 2, 2, 2, point) and packed.dtype == np.uint8, "payload")
    bits = np.unpackbits(packed, axis=-1, bitorder="little")
    need(not bits[..., n:].any(), "padding")
    i, j, w = e.T
    neg = w < 0
    counts = np.zeros((3, 2, 2, 2, 2), np.int32)
    for a in range(3):
        top, _ = events(values[a], int(neg.sum()))
        for t, v, l in np.ndindex(2, 2, 2):
            y = bits[a, t, v, l, :n]
            diff = y[i] != y[j]
            counts[a, t, v, l] = (diff.sum(), (diff != neg).sum())
            need(counts[a, t, v, l, t] == top[t, v, l], "full original score")
    return counts


def run_trial(n, e, seed, sweeps=SWEEPS):
    verify_edges(n, e)
    res = [run_arm(n, e, z, seed, sweeps) for z in range(3)]
    values, packed = (np.stack(p) for p in zip(*res))
    validate(n, e, values, packed, sweeps)
    return values, packed


def path(name, seed):
    return CACHE / name / (str(seed) + ".bin")


def encode(binding, trace, bits):
    head = bytes.fromhex(binding) + struct.pack("<II", trace.shape[1], bits.shape[-1])
    body = head + trace.astype("<i4", copy=False).tobytes() + bits.tobytes()
    return hashlib.sha256(body).digest() + zlib.compress(body, 3)


def read(file, binding, n, e):
    data = file.read_bytes()
    v = zlib.decompress(data[32:])
    need(
        hashlib.sha256(v).digest() == data[:32] and v[:32] == bytes.fromhex(binding),
        "binding",
    )
    height, width = struct.unpack_from("<II", v, 32)
    need(
        width == (n + 7) // 8
        and 1 < height <= 41 * SWEEPS + 1
        and len(v) == 40 + height * 384 + width * 24,
        "length",
    )
    values = np.frombuffer(v, dtype="<i4", offset=40, count=height * 96).reshape(
        3, height, 2, 2, 8
    )
    bits = np.frombuffer(v, dtype=np.uint8, offset=40 + height * 384).reshape(
        3, 2, 2, 2, width
    )
    return values, bits, validate(n, e, values, bits)


def nonce(key, name, seed, n, sha):
    return value_digest([key, name, seed, n, sha, lift.seed_for(name, K, seed)])


def one(task):
    key, name, g, port = task
    n, e = signed(name, g, port)
    sha = lift.base.filekey(e)
    files = {}
    for seed in SEEDS:
        p = path(name, seed)
        h = nonce(key, name, seed, n, sha)
        if not p.exists():
            trace, bits = run_trial(n, e, lift.seed_for(name, K, seed))
            p.parent.mkdir(exist_ok=True, parents=True)
            tmp = p.with_suffix(".part")
            tmp.write_bytes(encode(h, trace, bits))
            tmp.replace(p)
        read(p, h, n, e)
        files[str(seed)] = digest(p)
    return name, dict(graph=sha, files=files)


def inputs(workers):
    need(1 <= workers <= 16, "workers")
    with worker_lock(ROOT / "run.lock"):
        p, gs, ports = plan()
        key = sealed(PLAN, p)
        print("PLAN", key, flush=True)
        tasks = [
            (key, name, gs[name], ports[name])
            for name in sorted(gs, key=lambda g: lift.base.rng_seed(d.ID, g))
        ]
        completed = {}
        with ProcessPoolExecutor(workers) as pool:
            for name, hashes in pool.map(one, tasks):
                need(name not in completed, "duplicate")
                completed[name] = hashes
                if len(completed) % 6 == 0:
                    print(lift.base.stamp(), "VERIFIED", len(completed), N, flush=True)
        need(
            len(completed) == len(set(x["graph"] for x in completed.values())) == N,
            "grid",
        )
        print("FROZEN", sealed(FROZEN, dict(plan=key, records=completed)), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=("run", "status"))
    arg.add_argument("--workers", type=int, default=2)
    args = arg.parse_args()
    if args.action == "status":
        print("RECORDED", len(list(CACHE.glob("*/*.bin"))), N * 3, FROZEN.exists())
    else:
        inputs(args.workers)
