import itertools
import unittest

import numpy as np
from experiments.charged_replay_v1.test_study import fixture
from . import study as s


class Faces(unittest.TestCase):
    def test_schedules(self):
        # Exhaustive enumeration over every start, end, goal and order.
        for start, end in itertools.product(range(8), repeat=2):
            reachable = {start}
            for order in itertools.permutations(range(3)):
                x = start
                for j in order:
                    x = (x & ~(1 << j)) | (end & (1 << j))
                    reachable.add(x)
            for g in range(8):
                args = tuple(
                    np.array([n], dtype=np.uint32) for n in (g, start, start ^ end)
                )
                self.assertEqual(s.reachable(*args), g in reachable)

    def test_recover_samples(self):
        m, y, _ = fixture("cut")
        # Both alternating colorings of a path.
        mask = sum(1 << i for i in range(1, 15, 2))
        goals = np.asarray([mask, 32767 - mask], dtype=np.uint32)
        for k in [17, 29, 43, 201, 285]:
            a = s.f.run_one(m, y, "a", k)
            r = s.evidence(m, y, "a", k, a, goals, 1)
            self.assertEqual(r["faces"], r["native"])
            self.assertGreaterEqual(r["orders"], r["explicit"])
        h = s.t.unpack(a["paid"]["raw"]).copy()
        h[0] ^= 1
        a["paid"]["raw"] = s.t.pack(h)
        with self.assertRaisesRegex(ValueError, "paid"):
            s.evidence(m, y, "a", k, a, goals, 1)

    def test_failed_draft(self):
        a = s.f.run_one(None, None, "graph", 123)
        r = s.evidence(None, None, "graph", 123, a, None, 0)
        self.assertFalse(r["valid"] or r["faces"] or r["native"])

    def test_no_cross_boundary(self):
        low = np.array([0b110, 0b001], dtype=np.uint32)
        free = np.array([0b001, 0b010], dtype=np.uint32)
        self.assertFalse(s.reachable(np.array([2, 4], dtype=np.uint32), low, free))
        self.assertTrue(s.reachable(np.array([2, 7], dtype=np.uint32), low, free))

    def test_unit(self):
        items = [
            dict(
                graph=str(k),
                seed=v,
                valid=1,
                exact=1,
                raw=0,
                late=0,
                explicit=0,
                orders=0,
                faces=1,
                native=1,
            )
            for k in range(72)
            for v in s.f.REPEAT
        ]
        a = s.summarize(items, s.f.REPEAT)
        self.assertEqual(a["tests"]["explicit"]["wins"], 1152)
        self.assertEqual(a["tests"]["orders"]["improved"], 72)
        with self.assertRaisesRegex(ValueError, "graphs"):
            s.summarize(items[1:], s.f.REPEAT)


if __name__ == "__main__":
    unittest.main()
