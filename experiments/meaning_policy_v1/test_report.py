import unittest
import numpy as np

from . import design as d, report as r, audit as a


class TestJudge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cs = d.cases()

    def test_all_tables(self):
        tab = a.validate_bank(self.cs, d.config())
        for c in self.cs:
            words = tab[c["id"]]
            for k in d.MODES:
                text, (l, b) = d.ask(c, k)
                a.check_prompt(c, k, dict(prompt=text, left=l, right=b), words.values())
            self.assertEqual({k: v[1] for k, v in r.parse(c["tables"]).items()}, words)
        with self.assertRaises(Exception):
            r.parse(
                "Plan A maps zero to red and one to blue. Plan B maps zero to red and one to blue."
            )

    def test_ties_and_order(self):
        expr = self.cs[0]["tables"]
        values = {k: [42, 0.0, 0.0] for k in d.MODES}
        equal = r.decide(expr, values)
        self.assertEqual(equal["state"], ("blue", -1, 84, 2))
        self.assertEqual(equal["rule"], ("red", 0, 84, 2))
        values["rule_yes"] = [42, 0.0, 1.0]
        values["rule_no"] = [42, 0.0, 2.0]
        res = r.decide(expr, values)
        self.assertEqual(res["rule"], ("red", 0, 84, 2))
        self.assertEqual(res["short"], ("blue", 1, 42, 1))

    def test_oracle_pairing(self):
        # Exercise indexing with explicit true and reversed mappings.
        local = {}
        for c in self.cs:
            f, w, i, o, y, g = idx = tuple(c["settings"])
            for arm in r.ARMS:
                for t in d.TAGS:
                    k = arm + "_" + t
                    local[idx, k] = (
                        d.old.NAMES[w][i ^ y ^ int(t == "base" and g == 1)],
                        16,
                        1,
                    )
        _, pred, counts = r.panel(self.cs, local)
        self.assertEqual(counts["short_base"]["patterns"], [0, 0, 6144, 0])
        self.assertEqual(counts["state_fresh"]["patterns"], [0, 6144, 0, 0])
        np.testing.assert_array_equal(pred["short_base"], 1 - pred["full_fresh"])

    def test_four_gram(self):
        a.verify_grams(list("000a000b000"), list("000b000a000"))
        with self.assertRaises(Exception):
            a.verify_grams(list("00a00b00"), list("00b00a00"))


if __name__ == "__main__":
    unittest.main()
