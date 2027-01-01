from itertools import combinations
import unittest

from . import exact


class TestCertificates(unittest.TestCase):
    def test_all_four_vertex_masks(self):
        edges = list(combinations(range(4), 2))
        for signs in range(64):
            g = dict(n=4, edges=edges, mixed=[j for j in range(6) if (signs >> j) & 1])
            for t, (score, y) in enumerate(exact.prove(g)):

                def count(x):
                    return sum(
                        (((x >> i) & 1) != ((x >> j) & 1)) != (t and a in g["mixed"])
                        for a, (i, j) in enumerate(edges)
                    )

                self.assertEqual(score, max(map(count, range(16))))
                self.assertEqual(score, count(y))

    def test_disconnected(self):
        g = dict(n=7, edges=[[1, 2], [2, 3], [3, 1], [4, 6]], mixed=[1])
        self.assertEqual([r[0] for r in exact.prove(g)], [3, 4])
