from collections import defaultdict
import json
from unittest.mock import patch
import unittest

import numpy as np

from . import report as r, audit as a
from . import design as d


class Arithmetic(unittest.TestCase):
    def test_match_independent(self):
        rng = np.random.default_rng(5)
        n = 48
        hits = {t: rng.integers(0, 2, (n, 16, 2, 12), dtype=np.int8) for t in a.TAGS}
        bits = {
            k: rng.integers(0, 2, (2, 576)) for k in ("factor4", "direct4", "factor2")
        }
        counts = {
            m: np.array(
                [
                    np.bincount(2 * b[0, s : s + 24] + b[1, s : s + 24], minlength=4)
                    for s in range(0, 576, 24)
                ]
            ).reshape(24, 2, 2)
            for m, b in bits.items()
        }
        v = r.combine(hits, counts)
        cross = a.expand(
            {k: {f: x[:, :, :, r.POS[f]] for f in a.KEYS} for k, x in hits.items()},
            bits,
        )
        self.assertEqual(set(v), set(cross))
        for key in v:
            np.testing.assert_array_equal(v[key], cross[key].transpose(2, 0, 1))
        gs = {}
        strata = defaultdict(list)
        for i in range(n):
            nbits, density, style = d.CELLS[i // 2]
            gs["p%04d" % i] = dict(n=nbits, density=density, wording=style)
            strata[nbits, density, style].append(i)
        item = dict(parsed=1, usable=1, interactions=1, prompt=122, completion=3)
        programs = {(g, t): item for g in gs for t in a.TAGS}
        totals = {k: {h: v * n for h, v in item.items()} for k in a.TAGS}
        costs = dict(factor4=311.0, factor2=155.5, direct4=363.0)
        first = r.summarize(gs, v, programs, counts, costs)
        with patch.object(a, "NUM", n):
            second = a.statistics(cross, strata, bits, costs, totals)
        a.check_equal(second, first, "synth")

    def test_ideal(self):
        key = "p0000"
        g = d.wire(key, d.draw(d.CELLS[0], 1591))
        c = d.original.question(key, g)
        row, m = r.replay.formulation("compiler", c, g, None)
        row["interactions"] = 1
        self.assertTrue(a.qualify(dict(g, question=c["question"]), row))
        self.assertTrue(r.same_edges(g, m))
        model = json.loads(row["program"])
        model["objective"]["quadratic"][0][2] *= -1
        row["program"] = json.dumps(model)
        with self.assertRaises(Exception):
            a.qualify(dict(g, question=c["question"]), row)

    def test_known(self):
        zero = np.zeros((1, 16, 2, 12), dtype=np.int8)
        for t in (0, 1):
            zero[:, :, t, r.POS["early" + str(t)]] = 1
        q = r.per_pair(dict.fromkeys(a.TAGS, zero), 1, 0)
        self.assertTrue(np.all(q["known"] == 2))
        self.assertTrue(np.all(q["full"] == 0))
        self.assertTrue(np.all(q["adaptive"] >= q["late"]))


class TrajectoryVerification(unittest.TestCase):
    def test_replay_and_delayed_choice(self):
        from . import check_draws as verify

        name = "p0000"
        g = d.wire(name, d.draw(d.CELLS[0], 201))
        c = d.original.question(name, g)
        row, program = r.replay.formulation("compiler", c, g, None)
        row["usable"] = "1"
        writers = {k: row for k in a.TAGS}
        results = {}
        for s in a.SEEDS:
            t = r.replay.simulate(name, s, {"compiler": program})["compiler"]
            data = {k: str(t[k]) for k in a.KEYS}
            for j, h in enumerate(t["streams"]):
                data["draws" + str(j)] = h
            for k in a.TAGS:
                results[k, s] = data.copy()
        item = (name, g, writers, results)
        self.assertEqual(verify.compare(item)[0], 48)
        results["fresh", a.SEEDS.start]["split11"] = "-1"
        with self.assertRaises(Exception):
            verify.compare(item)
