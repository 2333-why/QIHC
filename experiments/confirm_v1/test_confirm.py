import unittest, itertools, importlib.util
from .cohort import prior, generate, make_case, FAMILIES, exact
from .infer import search, pair, feedback
from .score import bits, CONTROL
from qihc.generic.bounded import objective, violations


class Confirm(unittest.TestCase):
    def test_report_groups(self):
        from .score import TESTS, group_scores

        for n in (46, 47, 48, 49):
            ds = "shift" if n == 49 else "confirm"
            case = dict(id="toy", family="KP", stage="main", dataset=ds)
            arms = [
                *TESTS[n],
                "joint",
                "base_pt",
                "small_pt",
                "fresh_pt",
                "witness_pt",
                "compile_pt",
            ]
            scores = {k: [[0, 1, 0]] * 3 for k in arms}
            scores["real"] = [[1, 1, 0]] * 3
            row = dict(scores=scores, valid={}, extra=dict(initial_valid=True))
            summary = group_scores(n, [case], [row])[ds]
            self.assertEqual(summary["counts"]["real"], [3, 3, 0])
            for arm in TESTS[n]:
                z = summary["contrasts"][arm]
                self.assertEqual(z["wins"], 3)
                self.assertEqual("holm" in z, n in (46, 48))
            if n == 49:
                self.assertIn("joint-real", summary["extra_contrasts"])

    def test_pool(self):
        self.assertEqual(len(prior().k), 150)
        rows = list(itertools.islice(generate(), 1380))
        self.assertEqual(len({c["id"] for c, m in rows}), 1380)
        self.assertEqual(sum(c["dataset"] == "confirm" for c, m in rows), 1200)
        self.assertFalse(any("gold" in c for c, m in rows))

    @unittest.skipUnless(importlib.util.find_spec("pyscipopt"), "CPU solver")
    def test_exact(self):
        for family in FAMILIES:
            m = make_case(family, 7, 451, "toy")["gold"]
            r = exact(m)
            z = [
                objective(m, list(x))
                for x in itertools.product([0, 1], repeat=7)
                if not violations(m, list(x)).sum()
            ]
            self.assertEqual(
                (min if m["objective"]["sense"] == "min" else max)(z), r["optimum"]
            )
            self.assertEqual(bits(r, r["x"]), [1, 1, 0])
            self.assertEqual(bits(r, None), [0, 0, 0])

    def test_search(self):
        c = make_case("MIS", 7, 452, "toy")
        m = c.pop("gold")

        def rank(text, k):
            self.assertIn("first two batches", text)
            return list(range(k))

        res = search(c, m, rank)
        self.assertEqual(len(res), 3)
        for a in res:
            self.assertTrue(set(CONTROL + ["real"]) <= set(a))
        self.assertEqual(search(c, None, rank), [None] * 3)

    def test_feedback(self):
        c = make_case("KP", 7, 453, "toy")
        m = c.pop("gold")
        other = make_case("KP", 7, 454, "toy")["gold"]
        self.assertIsNone(pair(c, m, m)["b"])
        r = pair(c, m, other)
        self.assertEqual(
            sum(feedback(r, lambda t, k: [0.0, 0.0])["actions"].values()), 0
        )
