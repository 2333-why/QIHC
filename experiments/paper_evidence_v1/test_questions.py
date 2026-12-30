"""Check the independent reconstruction against exhaustive small cases."""

from itertools import combinations, permutations
from random import Random
from .feedback import matching_cost, corrected
import unittest

from .questions import digits, incidence, mask_of, rank, result, solve


class RequestChecks(unittest.TestCase):
    def test_every_four_vertex_graph_including_isolates(self):
        n = 4
        all_pairs = list(combinations(range(n), 2))
        for encoded in range(1 << len(all_pairs)):
            edges = [e for k, e in enumerate(all_pairs) if (encoded >> k) & 1]
            for family in ("MCP", "MIS", "MAXCUT", "MVC", "MDS"):
                field = "nonedges" if family == "MCP" else "undirected edges"
                data = {field: edges}
                spec = incidence(family, n, data)
                scores = {}
                for mask in range(1 << n):
                    x = digits(mask, n)
                    self.assertEqual(mask_of(x), mask)
                    if family == "MAXCUT":
                        ok = True
                        score = sum(x[i] != x[j] for i, j in edges)
                    elif family == "MVC":
                        ok = all(x[i] or x[j] for i, j in edges)
                        score = -sum(x)
                    elif family == "MDS":
                        reached = {i for i in range(n) if x[i]}
                        for i, j in edges:
                            if x[i] or x[j]:
                                reached.update([i, j])
                        ok = len(reached) == n
                        score = -sum(x)
                    else:
                        ok = all(not (x[i] and x[j]) for i, j in edges)
                        score = sum(x)
                    fail, cost = rank(spec, x)
                    self.assertEqual((not fail, -cost), (ok, score))
                    if ok:
                        scores[mask] = score
                goals = {k for k, v in scores.items() if v == max(scores.values())}
                self.assertEqual(solve(family, n, data), goals, (family, encoded))

    def test_tied_packs_and_invalid_returns(self):
        data = dict(weights=[1, 2, 2, 4], values=[1, 2, 2, 2], capacity=3)
        spec = incidence("KP", 4, data)
        goals = solve("KP", 4, data)
        self.assertEqual(goals, {3, 5})
        self.assertEqual(result([1, 0, 1, 0], spec, goals), (1, 1))
        self.assertEqual(result([0, 1, 0, 0], spec, goals), (1, 0))
        for x in (None, [1, 0], [0, 1, 1, 0], [1, 1, 0, 1], [1, 1, 0, -1]):
            self.assertEqual(result(x, spec, goals), (0, 0))
        data["capacity"] = 0
        self.assertEqual(solve("KP", 4, data), {0})

    def test_row_distance_against_every_permutation(self):
        rng = Random(31)
        for m in range(6):
            for n in range(6):
                for _ in range(10):
                    left = [rng.randrange(8) for _ in range(m)]
                    right = [rng.randrange(8) for _ in range(n)]
                    a = left + [0] * max(n - m, 0)
                    b = right + [0] * max(m - n, 0)
                    expected = min(
                        sum((x ^ y).bit_count() for x, y in zip(a, p))
                        for p in permutations(b)
                    )
                    self.assertEqual(matching_cost(left, right), expected)

    def test_exchange_odd_sums_and_graph_support(self):
        triangle = {"undirected edges": [[0, 1], [0, 2], [1, 2]]}
        cover = incidence("MVC", 3, triangle)
        question = 'choose\n{"undirected edges":[[0,1],[0,2],[1,2]]}'
        draft = (
            *cover[:4],
            [([1, 0, 1], "ge", 1), ([0, 1, 1], "ge", 1), ([1, 0, 0], "ge", 1)],
            [],
        )
        self.assertEqual(corrected(question.replace("\n", " "), draft), ("none", draft))
        self.assertEqual(corrected(question, draft), ("pair", cover))
        self.assertEqual(corrected(question, cover), ("none", cover))
        edge = (cover[0], "max", [0] * 3, [[0, 1, -1]], [], [])
        _, norm = corrected("for side labels.", edge)
        self.assertEqual(norm[2:4], ([1, 1, 0], [[0, 1, -2]]))
        self.assertEqual(corrected("for side labels.", norm), ("none", norm))

    def test_wrong_answer_preferred_to_all_cut_optima(self):
        spec = incidence("MAXCUT", 3, {"undirected edges": [[0, 1], [1, 2]]})
        cols, sense, _, quad, rows, other = spec
        wrong = (cols, sense, [-1, -1, -1], quad, rows, other)
        target = min(rank(wrong, digits(mask, 3)) for mask in (2, 5))
        self.assertLess(rank(wrong, [0, 0, 0]), target)
        self.assertEqual(rank(spec, [0, 1, 0]), (0, -2))
        self.assertEqual(rank(spec, [1, 0, 1]), (0, -2))
