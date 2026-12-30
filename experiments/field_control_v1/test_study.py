import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from experiments.charged_replay_v1.test_study import fixture
from . import study as s


class Fields(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m, cls.y, cls.trace = fixture("cut")

    def test_units_and_sign(self):
        r = s.engine.block
        k, e = s.relation(r(self.m), r(self.y))
        self.assertEqual(k, 1)
        self.assertEqual(e.tolist(), [-1] + [0] * 14)
        with self.assertRaisesRegex(ValueError, "exchange"):
            s.relation(r(self.y), r(self.m))
        p = copy.deepcopy(self.m)
        p["objective"]["quadratic"][0][2] = -1
        y = s.old.project("for side labels.", p)[0]
        unit, bias = s.relation(r(p), r(y))
        self.assertEqual(unit, 2)
        self.assertEqual(bias[0], -1.5)
        z = s.run_one(p, y, "x", 103)
        self.assertGreater(z["terms"], 0)

    def test_reproduce_two_paths(self):
        for j, seed in enumerate(s.old.SEEDS):
            a = s.run_one(self.m, self.y, "a", seed)
            for arm in ("raw", "full"):
                p, end = s.old.arrays(self.trace, arm, j)
                np.testing.assert_array_equal(s.t.unpack(a["paid"][arm]), p)
                self.assertEqual(end, a["end"][arm])
                self.assertIn(a["prefix"][arm], p[:1792])
            self.assertEqual(set(a["end"]), set(s.ARMS))
            self.assertEqual(s.dyn.objective_scale, s.objective_scale)

    def test_same_scale(self):
        m = copy.deepcopy(self.y)
        m["objective"]["linear"][0] += 1
        m["objective"]["linear"][1] -= 1
        self.assertEqual(s.objective_scale(m), s.objective_scale(self.y))
        z = s.run_one(m, self.y, "equal", 37)
        self.assertEqual(z["paid"]["common"], z["paid"]["native"])
        self.assertEqual(z["end"]["common"], z["end"]["native"])

    def test_identical_and_missing(self):
        z = s.run_one(self.y, self.y, "a", 101)
        self.assertEqual(len(set(z["end"].values())), 1)
        self.assertEqual(s.run_one(None, None, "a", 101)["end"], {})

    def test_cluster(self):
        rows = []
        for g in range(72):
            for seed in s.REPEAT:
                r = dict(graph=str(g), seed=seed, valid=1, changed=1, block=1, terms=47)
                for arm in s.ARMS:
                    r[arm] = dict(
                        hit=int(arm == "full" and g % 2 == 0), seen=1, prefix=0
                    )
                rows.append(r)
        v = s.compare(rows, s.REPEAT)
        self.assertEqual(v["tests"]["native"]["delta"], 0.5)
        self.assertEqual(v["tests"]["common"]["improved"], 36)
        with self.assertRaisesRegex(ValueError, "sample"):
            s.compare(rows[:-1], s.REPEAT)

    def test_bound_file(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(s, "OUT", Path(temp)),
            patch.object(s, "SEEDS", s.old.SEEDS),
        ):
            p = Path(temp) / "pred.json"
            t = Path(temp) / "trace.json"
            s.save(p, dict(value=dict(model=self.m), case_id="a"))
            s.save(t, dict(data=self.trace))
            q = dict(id="a", question="for side labels.")
            args = ("new", q, s.digest(p), s.digest(t), "sample")
            with patch.object(s.old, "paths", return_value=(p, t)):
                h = s.replay_one(args)
                self.assertEqual(h, s.replay_one(args))
                rows = s.mark((*args, h, dict(gold=self.y, optimum=14)))
                self.assertEqual(len(rows), 3)
                self.assertTrue(
                    all(r["full"]["seen"] >= r["full"]["hit"] for r in rows)
                )
                f = s.path("new", "a")
                item = s.load(f)
                item["data"]["trials"][0]["end"]["raw"] = 0
                s.save(f, item)
                with self.assertRaisesRegex(ValueError, "old row"):
                    s.replay_one(args)


if __name__ == "__main__":
    unittest.main()
