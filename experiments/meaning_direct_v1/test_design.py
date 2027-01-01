import unittest
import torch
from . import design as d
from .decode import Control


class TestAnswer(unittest.TestCase):
    def simulate(self, reason):
        n = 5
        cap = [19, 25, 40]
        layer = Control(4, n, cap, reason, [151645, 151643], "cpu")
        ids = torch.zeros((3, 4), dtype=torch.long)
        for i in range(max(cap)):
            scores = torch.zeros((3, 151670))
            scores[:, int(15 + i % 2)] = 1.0
            scores[:, 3] = 2.0
            if i == 4:
                scores[1, 151645] = 3.0
            if i == 7:
                scores[2, 151668] = 3.0
            output = layer(ids, scores).argmax(1)
            ids = torch.cat((ids, output[:, None]), 1)
            if bool(layer.done(ids).all()):
                break
        self.assertTrue(bool(layer.done(ids).all()))
        for j, row in enumerate(ids[:, 4:].tolist()):
            v = d.parse(row, n, reason, cap[j])
            q = [6, 4, 7][j] if reason else 0
            self.assertEqual(v["prefix"], q)
            self.assertEqual(v["output"], q + 2 * n + (3 if reason else 1))
            self.assertEqual(v["decision"], [(q + 1) % 2] * n)

    def test_budgets(self):
        torch.set_num_threads(1)
        self.simulate(True)
        self.simulate(False)

    def test_bad_tokens(self):
        for row in ([58, 16, 11, 16, 61], [58, 16, 11, 18, 60], [58, 16, 16, 60]):
            with self.assertRaises(Exception):
                d.parse(row, 2, False, 6)
        with self.assertRaises(Exception):
            d.parse([58, 16, 11, 16, 60], 2, False, 4)

    def test_honest_count(self):
        spec = dict(n=3, prompt=[100, 80], cost=95)
        v = dict(
            prompt=80, output=15, cost=95, prefix=6, at_limit=1, decision=[1, 0, 0]
        )
        d.verify(v, spec, "reason")
        for bad in [
            dict(at_limit=0),
            dict(prefix=8),
            dict(decision=[1, 2, 1]),
            dict(cost=103),
            dict(output=14),
        ]:
            with self.assertRaises(Exception):
                d.verify({**v, **bad}, spec, "reason")
