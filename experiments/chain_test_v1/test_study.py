"""Fixtures for replay without access to the four new prediction sets."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from experiments.paper_evidence_v1.questions import solve
from . import study as s, design as d


def fixture():
    g = d.draw(15, 1, 0, 114301)
    c = d.question("fixture", g)
    y = s.compiler(c)
    raw = copy.deepcopy(y)
    raw["objective"]["linear"][0] -= 2
    goals = sorted(solve("MAXCUT", 15, {"undirected edges": g["edges"]}))
    opt = d.study.cut(goals[0], g["edges"])
    return c, g, y, raw, goals, opt


class Stage(unittest.TestCase):
    def test_fixed(self):
        c, g, y, m, goals, opt = fixture()
        _, proj, kind = d.study.contract(c, m)
        self.assertEqual((proj, kind), (y, "sym"))
        r = s.trial(m, y, c["graph"], 67, {})
        v = s.score_trial(r, m, y, g, c["graph"], goals, opt, 1)
        self.assertEqual(v["hits"]["faces"], v["hits"]["pre_native"])
        r["prefix"]["native"] ^= 1
        with self.assertRaises(ValueError):
            s.score_trial(r, m, y, g, c["graph"], goals, opt, 1)

    def test_parse(self):
        c, g, y, m, goals, opt = fixture()
        r = s.trial(None, None, c["graph"], 41, {})
        self.assertFalse(
            any(
                s.score_trial(r, None, None, g, c["graph"], goals, opt, 0)[
                    "hits"
                ].values()
            )
        )
        r["end"]["full"] = goals[0]
        with self.assertRaises(ValueError):
            s.score_trial(r, None, None, g, c["graph"], goals, opt, 0)

    def test_reverse(self):
        c, g, y, m, goals, opt = fixture()
        for key in y["objective"]["quadratic"]:
            key[-1] *= -1
        _, proj, _ = d.study.contract(c, y)
        a = s.trial(y, proj, c["graph"], 94, {})
        scores = s.score_trial(a, y, proj, g, c["graph"], goals, opt, 0)
        self.assertLessEqual(scores["hits"]["pre_native"], scores["hits"]["faces"])
        self.assertEqual(proj["objective"]["quadratic"], y["objective"]["quadratic"])

    def test_reuse(self):
        c, g, y, m, goals, opt = fixture()
        common = {}
        a = s.trial(y, y, c["graph"], 145, common)
        b = s.trial(m, y, c["graph"], 145, common)
        self.assertEqual(len(common), 1)
        for k in ("full", "sample", "local"):
            self.assertEqual(a["end"][k], b["end"][k])
        self.assertTrue(a["end"]["late"] == a["end"]["full"])

    def test_cache(self):
        c, g, y, m, goals, opt = fixture()
        ref = dict(gold=y, optimum=opt, x=[goals[0] >> i & 1 for i in range(g["n"])])
        prediction = dict(
            value=dict(model=m, raw="fixture"), prompt_tokens=103, completion_tokens=108
        )
        job = (c, dict.fromkeys(d.WRITERS, prediction), dict(version="test"))
        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(s, "TRACKS", Path(name)),
            patch.object(s, "SEEDS", (107,)),
            patch.object(s.prev.infer, "parse", return_value={"model": m}),
        ):
            gid, h = s.solve_one(job)
            self.assertEqual((gid, h), s.solve_one(job))
            data = s.grade_one((job, h, g, ref, goals))
            self.assertEqual(data["data"]["fresh"]["info"]["exact"], 1)
            p = s.file(gid)
            data = d.load(p)
            data["data"]["fresh"]["trials"][0]["seed"] += 1
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                s.solve_one(job)

    def test_pair(self):
        units = [(0,), (0,), (1,), (1,)]
        a = np.array([[1, 1], [1, 1], [-1, -1], [-1, -1]])
        b = np.ones_like(a)
        z = [a, b, -b, b, a, b, -a, -b]
        report = s.tests(units, z, rounds=201)
        self.assertEqual(report["training"]["delta"], 100.0)
        self.assertEqual(report["training"]["ci"], [100.0, 100.0])
        self.assertEqual(report["recoverable"]["ci"], [0.0, 0.0])
        self.assertEqual(report["recoverable"]["holm"], 1.0)
        self.assertEqual(report["weights"]["wins"], 8)
        self.assertEqual(report["weights"]["graphs_won"], 4)
        self.assertEqual(s.tests(units, z, 201), report)
        with self.assertRaises(ValueError):
            s.tests(units[:-1], z, 10)
