"""Compare the independent reconstruction with the sealed-run implementation."""

import copy
import json
import unittest

import numpy as np
from experiments.charged_replay_v1.test_study import fixture
from experiments.prospective_cuts_v1 import study as main
from . import cut_replay as replay
from . import cuts as audit
from .cut_export import signatures
from .questions import fields


class CutAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m, cls.y, _ = fixture("cut")
        g = dict(n=15, edges=[[j, j + 1] for j in range(14)])
        cls.c = main.d.panel.question("v000", g, "MAXCUT")
        cls.g = dict(question=cls.c["question"], n=15, opt=14, masks="[10922,21845]")

    def test_corrected_and_invalid(self):
        graph = audit.graph(self.g)
        info = dict(
            parsed=1,
            prompt=13,
            completion=42,
            kind="sym",
            program=json.dumps(self.m),
            raw_exact=0,
            corrected_exact=1,
        )
        before, after = audit.writer(info, graph, self.c["question"])
        self.assertEqual(after, fields(self.y))
        self.assertEqual(before, fields(self.m))
        missing = dict(info, parsed=0, kind="parse", program="null", corrected_exact=0)
        self.assertEqual(audit.writer(missing, graph, self.c["question"]), (None, None))
        with self.assertRaisesRegex(ValueError, "optimum set"):
            audit.graph(dict(self.g, masks="[10922]"))
        with self.assertRaisesRegex(ValueError, "cut"):
            audit.writer(dict(info, corrected_exact=0), graph, self.c["question"])

    def exercise(self, m, y, seed, exact):
        tag = "v000"
        goals = np.array([10922, 21845], dtype=np.uint32)
        trial = main.reach.f.run_one(m, y, tag, seed)
        info = main.reach.evidence(m, y, tag, seed, trial, goals, exact)
        models = tuple(map(fields, (m, y)))
        hashes = dict(
            zip(audit.SIGNATURES, signatures(m, tag, seed, trial), strict=True)
        )
        trial_masks = {
            key + "_mask": trial["prefix"][key] for key in ("raw", "late", "native")
        }
        row = dict(graph=tag, seed=seed, **trial_masks, **hashes, **info)
        row["witness"] = json.dumps(row["witness"])
        replay.verify(row, models, goals)
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            replay.verify(dict(row, paid_before="a" * 64), models, goals)
        with self.assertRaisesRegex(ValueError, "attainable"):
            replay.verify(dict(row, faces=1 - row["faces"]), models, goals)

    def test_reversed_signs_require_exact_support(self):
        ideal = audit.graph(self.g)[1]
        self.assertFalse(audit.reversed_cut(None, ideal))
        self.assertFalse(audit.reversed_cut(ideal, ideal))
        program = list(copy.deepcopy(ideal))
        program[1] = "min"
        self.assertTrue(audit.reversed_cut(program, ideal))
        program[3][0][2] = -1
        self.assertTrue(audit.reversed_cut(program, ideal))
        program[3].append([1, 0, 1])
        self.assertFalse(audit.reversed_cut(program, ideal))
        program[3].pop()
        program[3].append([0, 2, -2])
        self.assertFalse(audit.reversed_cut(program, ideal))

    def test_global_sign_in_maximization_coordinates(self):
        ideal = audit.graph(self.g)[1]
        program = copy.deepcopy(ideal)
        for term in program[3]:
            term[2] = -term[2]
        self.assertTrue(audit.reversed_cut(program, ideal))
        program[3][0][2] *= -1
        self.assertFalse(audit.reversed_cut(program, ideal))

    def test_exact_path(self):
        self.exercise(self.m, self.y, 198201, 1)

    def test_inexact_and_rescaled(self):
        bad = copy.deepcopy(self.m)
        bad["objective"]["quadratic"][0][2] = -1
        bad["objective"]["sense"] = "min"
        y, _ = main.reach.old.project(self.c["question"], bad)
        self.exercise(bad, y, 198216, 0)

    def test_missing_change(self):
        # One free pair, both corners and the sample miss 01. Every state stays 00.
        codes = np.zeros(2384, dtype=np.uint32)
        codes[16:].reshape(37, 4, 16)[:, 1] = 3
        improved = np.ones(592, dtype=np.uint32)
        bounds, w = replay.oracle([1], codes, improved, 1)
        self.assertEqual(bounds, dict(explicit=0, orders=0, faces=1))
        self.assertEqual(w["unsampled"], 1)
        codes[16:].reshape(37, 4, 16)[0, 3, 0] = 3
        bounds, w = replay.oracle([1], codes, improved, 1)
        self.assertEqual(bounds, dict(explicit=0, orders=1, faces=1))
        self.assertIsNone(w)

    def test_missing_interactions(self):
        # Deliberately omit multiple true edges from a block. The two
        # nonfree bits of each boundary can vary across the 16 chains.
        rng = np.random.default_rng(91)
        edges = {(0, 1), (1, 2), (2, 0), (3, 4), (5, 2), (6, 1), (4, 6)}
        choices = [
            (x, sum((x >> i ^ x >> j) & 1 for i, j in edges)) for x in range(128)
        ]
        for free in (1, 7, 23, 31, 63, 127):
            z = np.zeros(2384, dtype=np.uint32)
            block = z[16:].reshape(37, 4, 16)
            low = rng.integers(0, 128, 16) & ~free
            block[:, 0] = low
            block[:, 1] = low | free
            expected = max(v for x, v in choices if x & ~free in low)
            self.assertEqual(replay.best_fixed_cut(z, 7, edges), expected)

    def test_statistical_units(self):
        a, b = {}, {}
        for g in range(72):
            for tag in audit.WRITERS:
                a[g, tag] = dict(corrected_exact=int(tag == "continued"))
                for seed in audit.SEEDS:
                    b[g, tag, str(seed)] = dict(
                        native=int(tag == "continued"), orders=0
                    )
        outcomes, counts = audit.effects(b, a)
        self.assertEqual([counts[k][1] for k in audit.TESTS], [1152, 72, 1152])
        for k in audit.TESTS:
            self.assertEqual(outcomes[k], [1] * 72)


if __name__ == "__main__":
    unittest.main()
