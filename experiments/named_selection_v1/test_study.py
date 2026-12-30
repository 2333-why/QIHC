"""Offline sanity checks on small public-form graph instances."""

from itertools import combinations
from unittest import TestCase

import numpy as np

from experiments.blind_transfer_v1.cohort import graph_model
from . import study as s


def toy():
    names = list("ABCDEFGHIJ")
    links = [(i, i + 1) for i in range(9)]
    text = "\n".join(
        ["head"] * 4
        + [
            "Names: " + ", ".join(names),
            "Pairs: " + ", ".join(names[i] + " and " + names[j] for i, j in links),
        ]
    )
    raw = graph_model("MVC", 10, dict(pairs=links[:-1]))
    gold = graph_model("MVC", 10, dict(pairs=links))
    return dict(id="demo", family="MVC", question=text), raw, dict(gold=gold, optimum=5)


class Checks(TestCase):
    def test_independent_scores(self):
        n = 4
        allpairs = list(combinations(range(n), 2))
        x = s.trace.decode(np.arange(1 << n, dtype=np.uint32), n)
        for i in range(1 << len(allpairs)):
            edges = {p for j, p in enumerate(allpairs) if i >> j & 1}
            for t in ("MVC", "MCP", "MIS"):
                ok, hit = s.direct_score(x, edges, t, 2)
                for a, flag, win in zip(x, ok, hit):
                    inside = set(combinations(np.flatnonzero(a), 2))
                    outside = set(combinations(np.flatnonzero(1 - a), 2))
                    want = dict(
                        MVC=not (outside & edges),
                        MCP=inside <= edges,
                        MIS=not (inside & edges),
                    )[t]
                    self.assertEqual(bool(flag), want)
                    self.assertEqual(bool(win), want and sum(a) == 2)

    def test_replayed_decisions_and_local(self):
        c, raw, ref = toy()
        m = s.vote.project(c["question"], raw)[1]
        self.assertEqual(len(m["constraints"]), 9)
        old = s.saved.choose(c["id"], c["question"], raw)
        data = s.observe(c["id"], raw, m, old["out"])
        ans = s.evaluate(c, ref, dict(**data, valid=True))
        for arm in s.ARMS:
            for a, b in zip(ans[arm]["online"], ans[arm]["oracle"]):
                self.assertLessEqual(a, b)
        self.assertEqual(len(data["seeds"]), 3)

    def test_failed_kept(self):
        c, _, ref = toy()
        z = s.observe("demo", None, None, {"raw": [None] * 3, "overlap": [None] * 3})
        ans = s.evaluate(c, ref, dict(**z, valid=False))
        self.assertEqual(ans["raw"]["corrected"], [0] * 3)
        self.assertTrue(all(not any(x) for a in ans.values() for x in a.values()))

    def test_differences(self):
        def arm(a, b, c):
            return dict(online=[a] * 3, oracle=[b] * 3, corrected=[c] * 3)

        rows = [
            dict(
                id=str(i),
                arms=dict(raw=arm(0, 1, 1), local=arm(0, 0, 0), full=arm(1, 1, 1)),
            )
            for i in range(12)
        ]
        checks = s.test_family(rows)
        self.assertEqual([checks[k]["total"] for k in s.TESTS], [36, 36, 36, 0])
        self.assertEqual(checks["late"]["holm"], 1)

    def test_changed_answer(self):
        c, raw, _ = toy()
        with self.assertRaisesRegex(ValueError, "endpoint mismatch"):
            s.observe(
                c["id"], raw, raw, dict(raw=[[1] * 10] * 3, overlap=[[1] * 10] * 3)
            )
