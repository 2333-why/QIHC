import unittest
from . import run as s


class ShortTest(unittest.TestCase):
    def test_clip_mean(self):
        self.assertEqual(s.choose_cap([(10, 7, 6)], 11, 6), (3, 11))
        self.assertEqual(s.choose_cap([(10, 7, 6)], 12, 6), (3, 11))

    def test_shorter_note_not_padded(self):
        self.assertEqual(s.choose_cap([(10, 4, 2), (10, 7, 6)], 25, 6), (3, 25))

    def test_no_leak(self):
        before = s.original.OUT
        with self.assertRaises(RuntimeError):
            with s.settings():
                self.assertEqual(s.original.PLAN_LIMIT, 662)
                self.assertEqual(s.original.FINAL_LIMIT, 256)
                self.assertEqual(s.audit.OUT, s.OUT)
                self.assertEqual(s.original.CHECK, s.OUT / "preflight.json")
                self.assertNotEqual(before, s.OUT)
                raise RuntimeError()
        self.assertEqual(s.original.OUT, before)
        self.assertEqual(s.audit.OUT, before)
        self.assertEqual(s.original.PLAN_LIMIT, 1536)

    def test_paired(self):
        keys = ["a", "b"]
        b = {k: dict(id=k, family="m", hit=0) for k in keys[::-1]}
        a = {
            k: dict(id=k, family="m", hits=dict(full=[1, 0, 0], highs=[1]))
            for k in keys
        }
        b["b"]["hit"] = 1
        v = s.deltas(a, b)
        self.assertAlmostEqual(v["full"]["delta"], -1 / 6)
        self.assertEqual(v["highs"]["delta"], 0.5)
        self.assertEqual(v["highs"]["worse"], 0)
        self.assertEqual(v["full"]["improved"], 1)
        self.assertGreaterEqual(v["full"]["holm"], v["full"]["p"])


if __name__ == "__main__":
    unittest.main()
