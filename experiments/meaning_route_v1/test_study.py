"""Small exhaustive check of every corner on every visited independent set."""

import itertools
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from . import study as s


def simulated(n, e, seed, steps, assumption):
    mask = (1 << 32) - 1
    state = 0xDA3E39CB94B95BDB + seed

    def word():
        nonlocal state
        a = state
        state = (6364136223846793005 * a + 1442695040888963407) % (1 << 64)
        val = (((a >> 18) ^ a) >> 27) & mask
        r = a >> 59
        return ((val >> r) | (val << (32 - r))) & mask

    def rot(a, k):
        a &= mask
        return ((a << k) | (a >> (32 - k))) & mask

    keys = list(zip(*[[word() for _ in range(8)] for _ in range(4)]))

    def next_value(lane):
        a, b, c, d = keys[lane]
        val = (rot(a + d, 7) + a) & mask
        keys[lane] = (a ^ b ^ d, a ^ b ^ c, a ^ c ^ ((b << 9) & mask), rot(b ^ d, 11))
        return val // 2

    # Assign one PCG spin at a time across all eight lanes.
    x = [list(k) for k in zip(*[[word() >> 31 for _ in range(8)] for _ in range(n)])]
    adj = [set() for _ in range(n)]
    graph = e.tolist()
    for u, v, w in graph:
        adj[u].add(v)
        adj[v].add(u)
    colors = []
    for i in sorted(range(n), key=lambda j: -len(adj[j])):
        for block in colors:
            if not adj[i].intersection(block):
                break
        else:
            block = []
            colors.append(block)
        block.append(i)

    def score(y, t):
        return sum(y[i] ^ y[j] ^ (t and w < 0) for i, j, w in graph)

    def step(block):
        r = np.empty((2, 2, 8), np.int32)
        for k, y in enumerate(x):
            for t in (0, 1):
                r[t, 0, k] = score(y, t)
                best = 0
                for free in itertools.product((0, 1), repeat=len(block)):
                    z = y[:]
                    for i, b in zip(block, free):
                        z[i] = b
                    best = max(best, score(z, t))
                r[t, 1, k] = best
        return r

    out = [step([])]
    order = list(range(len(colors)))
    high = max(1.0, 0.5 * math.sqrt(2 * len(e) / n))
    for idx in range(steps):
        T = high + (0.125 - high) * idx / (steps - 1)
        for i in range(len(order) - 1, 0, -1):
            p = (word() * (i + 1)) >> 32
            order[i], order[p] = order[p], order[i]
        for c in order:
            for i in colors[c]:
                for k, y in enumerate(x):
                    z = y[:]
                    z[i] ^= 1
                    change = [score(z, t) - score(y, t) for t in range(2)]
                    gain = change[assumption] if assumption != 2 else sum(change) // 2
                    probability = 1 / (1 + math.exp(-gain / T))
                    if next_value(k) < min(
                        2**31 - 1, math.floor(2**31 * probability + 0.5)
                    ):
                        y[i] ^= 1
            out.append(step(colors[c]))
    return np.array(out)


class Replay(unittest.TestCase):
    def test_exhaustive(self):
        for n in (4, 7, 8):
            e = np.array(
                [
                    [i, j, 1 - 2 * ((i + j) % 2)]
                    for i, j in itertools.combinations(range(n), 2)
                    if (i + 2 * j) % 3
                ],
                np.int32,
            )
            for mode in range(3):
                log, _ = s.run_arm(n, e, mode, 83, 5)
                self.assertTrue(np.array_equal(log, simulated(n, e, 83, 5, mode)))

    def test_tied(self):
        e = np.array([(0, 1, -1)], np.int32)
        log, bits = s.run_trial(3, e, 111, 4)
        self.assertTrue(np.all(log[:, 1:, :, 1] == 1))
        scores = s.validate(3, e, log, bits, 4)
        self.assertTrue(np.all(scores.sum(-1) == 1))
        self.assertTrue(np.all(bits[:, 1] == 0))

    def test_change(self):
        e = np.array([(0, 1, -1), (0, 2, 1), (1, 2, 1), (2, 4, -1)], np.int32)
        log, bits = s.run_trial(5, e, 110, 12)
        a, b = log.copy(), bits.copy()
        a[1, 1, 0, 1, 3] = -1
        with self.assertRaises(ValueError):
            s.validate(5, e, a, b, 12)
        b[0, 0, 0, 0, 0] |= 128
        with self.assertRaises(ValueError):
            s.validate(5, e, log, b, 12)

    def test_round_trip(self):
        e = np.array([(0, 1, -1), (1, 3, 1), (2, 4, -1), (4, 6, 1)], np.int32)
        trace, bits = s.run_trial(11, e, 19)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.bin"
            path.write_bytes(s.encode("03" * 32, trace, bits))
            other, returned, _ = s.read(path, "03" * 32, 11, e)
            self.assertTrue(
                np.array_equal(trace, other) and np.array_equal(bits, returned)
            )
            with self.assertRaises(ValueError):
                s.read(path, "30" * 32, 11, e)

    def test_first_best(self):
        q = np.zeros((7, 2, 2, 8), np.int32)
        q[3, 1, 1, 3] = q[3, 1, 1, 2] = q[4, 1, 1, 0] = 4
        val, pos = s.events(q, 2)
        self.assertEqual(pos[1, 1, 0].tolist(), [3, 2])
        self.assertEqual(pos[1, 0, 0].tolist(), [-1, -1])
        self.assertEqual(val[1, 0, 0], 2)
