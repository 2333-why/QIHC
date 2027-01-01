import unittest
from unittest.mock import patch
from . import design as d
from . import decode as g
from collections import Counter


class Scope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = d.cases()

    def test_design(self):
        self.assertEqual(len(self.rows), 6144)
        self.assertEqual(
            Counter(x["settings"][0] for x in self.rows), dict.fromkeys(range(32), 192)
        )
        self.assertEqual(len(d.TESTS), 11)
        prompts = set()
        for a, b in zip(self.rows[::2], self.rows[1::2], strict=True):
            self.assertEqual(a["pair"], b["pair"])
            self.assertEqual(d.local(a["question"], "P"), d.local(b["question"], "P"))
            self.assertNotEqual(
                d.local(a["question"], "Q"), d.local(b["question"], "Q")
            )
            for mode in d.QUERY:
                x, l = d.ask(a, mode)
                y, r = d.ask(b, mode)
                self.assertEqual(l, r)
                self.assertEqual(sorted(x), sorted(y))
                prompts.update((x, y))
        self.assertEqual(len(prompts), 52224)

    def test_omission(self):
        for role in ("P", "Q"):
            for c in self.rows[::73]:
                orig, l = d.ask(c, role + "0")
                short, r = d.ask(c, "only" + role + "0")
                self.assertEqual(l, r)
                self.assertEqual(orig.splitlines()[-1], short.splitlines()[-1])
                self.assertIn(short.splitlines()[0], orig.splitlines()[:2])
            for bad in ("P and Q", "broken\nline", role + "\n" + role):
                with self.assertRaises(Exception):
                    d.local(bad, role)

    def test_resume(self):
        data = {"a" * 64: [15, 2.0, 3.0], "b" * 64: [16, -2.0, 4.0]}
        row = dict(protocol="a", index=5, table=data, hash=d.value_digest(data))
        with patch.object(g.d, "CHUNK", 2):
            self.assertEqual(g.validate(row, "a", 5, data), data)
            for alt, i, keys in (("b", 5, data), ("a", 4, data), ("a", 5, [])):
                with self.assertRaises(Exception):
                    g.validate(row, alt, i, keys)
            data["a" * 64][2] += 1
            with self.assertRaises(Exception):
                g.validate(row, "a", 5)


if __name__ == "__main__":
    unittest.main()
