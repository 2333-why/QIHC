import unittest
import numpy as np
from . import study as s


def data():
    return dict(
        calls=[dict(kind="rank", input=500 + k, output=1) for k in range(6)],
        out=[
            dict(decision=dict(logits={a: [1, 2, 3, 4] for a in s.MODES})),
            None,
            dict(fixed=[]),
        ],
    )


class TestStudy(unittest.TestCase):
    def test_align(self):
        r = s.ranks(data())
        self.assertEqual([v[3] for v in r if v[0] == "real"], [502, 503])
        self.assertEqual([v[2] for v in r], [1, 2, 1, 2, 1, 2])

    def test_truncated_log(self):
        a = data()
        a["calls"].pop()
        with self.assertRaises(ValueError):
            s.ranks(a)

    def test_overflow(self):
        a = data()
        a["calls"] = a["calls"][1:]
        a["calls"][0] = dict(kind="rank", input=8500, output=0, overflow=True)
        a["out"][0]["decision"]["logits"]["blind"] = None
        r = s.ranks(a)
        self.assertEqual(len(r), 5)
        self.assertEqual(r[1], ["real", 17, 1, 502, 0])

    def test_zero_selector(self):
        a = data()
        a["out"] = [None] * 3
        a["calls"] = []
        self.assertEqual(s.ranks(a), [])

    def test_seed_accounting(self):
        r = [dict(generation=[["fresh", 1, 500, 500]], ranking=s.ranks(data()))]
        c = s.summarize(r)
        self.assertEqual(c["real"]["inputs"], 1005)
        self.assertAlmostEqual(c["real"]["one_seed"]["saved"], 335 / 1335)
        self.assertAlmostEqual(c["real"]["three_seeds"]["saved"], 1005 / 2005)
        self.assertEqual(c["compile"]["calls"], 0)

    def test_recovery(self):
        a = dict(usage=dict(prompt_tokens=5, completion_tokens=2))
        g = s.generations(dict(fresh=dict(calls=[a]), compile=dict(calls=[a])))
        self.assertEqual(g, [["fresh", 1, 5, 2], ["compile", 1, 5, 2]])


if __name__ == "__main__":
    unittest.main()
