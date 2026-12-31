"""Paired signed tori. Only the destinations of vertical edges can differ."""

import hashlib
import numpy as np
from experiments.scale_cut_v1.engines import need, verify_edges

SIZE = 256
N = SIZE * SIZE
M = 2 * N
PAIRS = tuple(f"q{j:03}" for j in range(1, 33))
KINDS = ("grid", "shuffle")


def key(item, aspect):
    h = hashlib.sha256(f"paired-signed-grid-v1|{item}|{aspect}".encode())
    return int.from_bytes(h.digest()[:8], "little")


def descriptor(item, size=SIZE):
    need(size >= 6 and size % 2 == 0, "even side length")
    sg = np.random.default_rng(key(item, "signs"))
    sign = sg.integers(0, 2, size=(2, size, size), dtype=np.int8) * 2 - 1
    ids = (
        np.random.default_rng(key(item, "labels")).permutation(size**2).astype(np.int32)
    )
    vertical = np.tile(np.arange(size, dtype=np.int32), (size, 1))
    rnd = np.random.default_rng(key(item, "wire"))
    for i in range(size):
        for parity in (0, 1):
            for w in (-1, 1):
                columns = np.flatnonzero(sign[1, i, parity::2] == w) * 2 + parity
                vertical[i, columns] = rnd.permutation(columns)
    return ids, sign, vertical


def construct(ids, sign, vertical, kind):
    size = vertical.shape[0]
    n = size * size
    need(kind in KINDS and ids.shape == (n,) and sign.shape == (2, size, size), "shape")
    grid = ids.reshape((size, size))
    right = np.roll(grid, -1, axis=1)
    dest = np.roll(grid, -1, axis=0)
    if kind == "shuffle":
        dest = np.take_along_axis(dest, vertical, axis=1)
    e = np.empty((2 * n, 3), np.int32)
    e[:, 0] = np.tile(ids, 2)
    e[:, 1] = np.stack((right, dest)).ravel()
    e[:, :2].sort(axis=1)
    e[:, 2] = sign.ravel()
    e = e[np.lexsort((e[:, 1], e[:, 0]))]
    verify_edges(n, e)
    return e


def degrees(e, n):
    return np.stack(
        [np.bincount(e[e[:, 2] == w, :2].ravel(), minlength=n) for w in (-1, 1)]
    )


def check_descriptor(ids, sign, vertical):
    size = len(vertical)
    t = np.arange(size)
    need(np.array_equal(np.sort(ids), np.arange(size**2)), "permutation")
    need(
        np.all(np.sort(vertical, axis=1) == t) and np.all((vertical - t) % 2 == 0),
        "matching",
    )
    need(
        np.array_equal(sign[1], np.take_along_axis(sign[1], vertical, axis=1)),
        "vertical signs",
    )
    need(np.all(abs(sign) == 1), "weights")


def squares(vertical):
    # A simple 4-cycle has exactly one horizontal edge in each of two
    # neighboring rows, with the corresponding two endpoints matched.
    step = (np.roll(vertical, -1, axis=1) - vertical) % len(vertical)
    return int(np.count_nonzero((step == 1) | (step == len(vertical) - 1)))


def pair(item, size=SIZE):
    desc = descriptor(item, size)
    check_descriptor(*desc)
    g, r = [construct(*desc, k) for k in KINDS]
    n = size**2
    a = degrees(g, n)
    need(np.array_equal(a, degrees(r, n)) and np.all(a.sum(0) == 4), "signed degrees")
    return dict(grid=g, shuffle=r), dict(grid=n, shuffle=squares(desc[2]))
