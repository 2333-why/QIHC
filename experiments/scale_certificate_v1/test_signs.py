"""Verify the sign implication and equal-template aggregation on synthetic cuts."""

from itertools import product
import unittest

from .signs import reverses, summarize


def draft(terms, sense="max"):
    return dict(
        variables=[{}, {}, {}],
        constraints=[],
        objective=dict(quadratic=terms, sense=sense),
    )


class SignAudit(unittest.TestCase):
    def test_exchange(self):
        support = {(0, 1): 1, (1, 2): 1}
        for q, r in product((-2, -1, 0, 1, 2), repeat=2):
            for sense, direction in [("max", 1), ("min", -1)]:
                terms = [(0, 1, q), (1, 2, r)]
                # Symmetrize each assignment with its global complement.
                choices = []
                for x in product((0, 1), repeat=3):
                    value = sum(
                        c * (x[i] * x[j] + (1 - x[i]) * (1 - x[j])) for i, j, c in terms
                    )
                    cut = sum(x[i] != x[j] for i, j in support)
                    choices.append((direction * value, cut))
                self.assertEqual(
                    reverses(draft(terms, sense), 3, support), max(choices)[1] == 0
                )
        self.assertFalse(reverses(None, 3, support))
        self.assertFalse(reverses(draft([(0, 1, 2)]), 3, support))
        with self.assertRaisesRegex(ValueError, "term"):
            reverses(draft([(0, 1, 2)] * 2), 3, support)

    def test_units(self):
        data = {"a": (3, 1, {(0, 1): 1}), "b": (3, 2, {(0, 1): 1, (1, 2): 1})}
        sft = {t: draft([(i, j, 1) for i, j in g[2]]) for t, g in data.items()}
        limits = [
            dict(
                template=t,
                copies="1024",
                seed=str(s),
                cut="1024",
                edges=str(len(g[2]) * 1024),
                clock="inclusive",
                cap_ms="25",
            )
            for t, g in data.items()
            for s in (101, 211, 307)
        ]
        self.assertEqual(summarize(data, sft, limits)["mean_cut_pct"], 75)
        with self.assertRaisesRegex(ValueError, "seeds"):
            summarize(data, sft, limits[:-1])
        limits[0]["clock"] = "solver"
        with self.assertRaisesRegex(ValueError, "deadline"):
            summarize(data, sft, limits)


if __name__ == "__main__":
    unittest.main()
