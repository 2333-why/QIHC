import unittest
from .lengths import by_length


class Lengths(unittest.TestCase):
    def test_closed_intervals(self):
        def row(n, v):
            return dict(tokens=n, valid=v, hits=dict(full=[v, 0, v], highs=[v]))

        rows = [row(1, 0), row(4, 1), row(5, 1)]
        self.assertEqual(
            by_length(rows, 4),
            dict(questions=2, parsed=1, generated=5, guided_hits=2, highs_hits=1),
        )
        self.assertEqual(by_length(rows, 0)["questions"], 0)
