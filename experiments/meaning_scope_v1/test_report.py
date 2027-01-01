import json
from itertools import product
import unittest
import numpy as np

from . import audit as a, design as d, report as r


class TestScope(unittest.TestCase):
    def test_parse(self):
        cs = d.cases()
        for c in cs:
            p, q = a.parse(c)
            self.assertEqual(p ^ q, c["truth"])
        c = cs[0]
        with self.assertRaises(Exception):
            a.parse(dict(c, truth=1))
        for mode in d.QUERY:
            text, labels = d.ask(c, mode)
            row = dict(prompt=text, left=labels[0], right=labels[1])
            a.validate_prompt(c, mode, row)
            with self.assertRaises(Exception):
                a.validate_prompt(c, mode, dict(row, right=labels[0]))

    def test_gaps(self):
        rng = np.random.default_rng(117)
        for i in range(50):
            row = {
                k: (14, 0.0, 0.0) if i == 0 else (17, *rng.integers(-3, 3, 2).tolist())
                for k in d.QUERY
            }
            obs = r.decisions({k: e - b for k, (_, b, e) in row.items()})
            for key, val in obs.items():
                self.assertEqual(val, a.choose(row, key)[:3])
                if not i:
                    self.assertEqual(val[-1], 0)

    def test_transfer_order(self):
        cs = [dict(id="z"), dict(id="a")]
        links = {c["id"]: {k: k for k in d.QUERY} for c in cs}
        tab = {
            k: [len(k), 0.0, 1.0] for k in sorted(d.QUERY, key=lambda h: (len(h), h))
        }
        orig = dict(lookup=links, table=tab)
        data = json.loads(json.dumps(orig, sort_keys=True))
        self.assertEqual(d.value_digest(orig), d.value_digest(r.ordered(data, cs)))
        del data["lookup"]["z"]["Q1"]
        with self.assertRaises(Exception):
            r.ordered(data, cs)

    def test_oracle_is_per_pair(self):
        def empty():
            return {k: np.zeros((1, 2, 2), dtype=np.int8) for k in r.replica.KEYS}

        h = dict(fresh=empty(), sft=empty())
        h["fresh"]["early0"][0, 0, 0] = 1
        h["fresh"]["early1"][0, 1, 1] = 1
        h["fresh"]["split00"][0, 0, 0] = 1
        mat = r.utility(h)
        self.assertEqual(mat["adaptive"][0, 1], 4)
        self.assertEqual(mat["early"][0, 1], 4)
        self.assertEqual(mat["late"][0, 1], 2)
        self.assertEqual(mat["split"][0, 1], 1)
        self.assertEqual(mat["sft"].sum(), 0)

    def test_paired_inference(self):
        # Toy arrays only. All model evidence comes from decoder checkpoints.
        rng = np.random.default_rng(301)
        h = {
            k: {f: rng.integers(0, 2, (5, 2, 2), dtype=np.int8) for f in r.replica.KEYS}
            for k in ("fresh", "sft")
        }
        views = {
            k + "_" + t: rng.integers(0, 2, (32, 96, 2))
            for k, t in product(r.ARMS, d.TAGS)
        }
        metric = {k: {"cost": 100} for k in views}
        stats = r.summarize(metric, views, h, 900.0)
        expected = a.statistics(
            metric,
            {k: v.reshape(3072, 2) for k, v in views.items()},
            900.0,
            {k: v / 2 for k, v in r.utility(h).items()},
        )
        a.check_equal(stats, expected, "toy panel")
        self.assertEqual(len(stats["tests"]), 11)
        for k, v in stats["tests"].items():
            arm = k.split("_")[-1] if "_" in k else "fresh"
            self.assertAlmostEqual(
                v["delta"], stats["percent"]["only_" + arm] - stats["percent"][k]
            )


if __name__ == "__main__":
    unittest.main()
