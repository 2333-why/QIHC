import unittest
from .study import METHODS, EXACT, merge, plan, aggregate, classic


def blank():
    return {a: {} for a in ("before", "after")}


def complete():
    return {k: [[1, 0]] * len(classic.trials(k)) for k in METHODS}


class TestFeedback(unittest.TestCase):
    def test_unchanged(self):
        c = blank()
        c["after"] = complete()
        same, j = plan(dict(before={"a": 1}, after={"a": 1}), c)
        self.assertTrue(same)
        self.assertFalse(j)
        self.assertEqual(merge(c, same, [])["before"], complete())

    def test_failure(self):
        c = blank()
        same, j = plan(dict(before=None, after=None), c)
        self.assertFalse(j)
        q = merge(c, same, [])
        for k in EXACT:
            self.assertEqual([None], q["after"][k])
        self.assertEqual([None] * 3, q["before"]["ga"])

    def test_reuse(self):
        c = blank()
        c["after"] = complete()
        c["before"]["guided"] = c["after"]["guided"]
        same, j = plan(dict(before={"a": 1}, after={"a": 2}), c)
        self.assertFalse(same)
        self.assertEqual(sorted(j), sorted(["sampling", *EXACT]))
        self.assertEqual(sum(map(len, j.values())), 7)
        self.assertNotIn(("before", "guided"), j["sampling"])
        ans = [(a, k, complete()[k]) for seq in j.values() for a, k in seq]
        self.assertEqual(merge(c, same, ans)["before"], complete())

    def test_new(self):
        c = blank()
        c["after"] = {k: complete()[k] for k in ("ga", "tabu", "guided")}
        same, j = plan(dict(before=dict(a=1), after=dict(a=1)), c)
        self.assertTrue(same)
        self.assertEqual(sum(map(len, j.values())), 5)
        ans = [(a, k, complete()[k]) for seq in j.values() for a, k in seq]
        self.assertEqual(merge(c, same, ans)["before"], complete())

    def test_pairing(self):
        def bits(x):
            return {
                a: {k: [x] * len(classic.trials(k)) for k in METHODS}
                for a in ("hits", "feasible")
            }

        s = aggregate(
            [dict(id=i, changed=1, before=bits(0), after=bits(1)) for i in range(5)], True
        )
        self.assertEqual(s["changed"], 5)
        for k, z in s["tests"].items():
            self.assertEqual(z["delta"], 1)
            self.assertEqual(z["gains"], 5 * len(classic.trials(k)))
            self.assertGreaterEqual(z["holm"], z["p"])
