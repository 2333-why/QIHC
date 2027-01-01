"""Synthetic checks for pairing, nuisance balance and two distinct readouts."""

from collections import Counter
import unittest
from . import design as d
from . import decode as gpu


def panel():
    graphs = {}
    for cell in d.prior.CELLS:
        j = 0
        for _ in range(24):
            while True:
                g = d.draw(*cell, j)
                j += 1
                if d.eligible(g):
                    break
            graphs[f"u{len(graphs):03d}"] = g
    return graphs


def evidence(sign, t, bias):
    out = {}
    for key in d.QUERY:
        if key == "choice":
            v = t
        elif key[0] == "d":
            v = t ^ int(key[1]) ^ int(key[2])
        else:
            v = (sign ^ (key[0] == "Q" and t)) ^ (1 - int(key[1]))
        b = bias.get(key[0], 0)
        out[key] = [0, b + (2 * v - 1)]
    return out


class Design(unittest.TestCase):
    def test_input(self):
        gs = panel()
        cases = d.examples(gs)
        self.assertEqual(len(cases), 1152)
        for c in cases:
            self.assertEqual(len(d.states(c)), 2)
            for t in d.QUERY:
                prompt, labels = d.query(c, t)
                self.assertTrue(prompt.startswith(c["question"]))
                self.assertTrue(set(labels).issubset(d.LEXICON))

    def test_balance(self):
        gs = panel()
        counts = Counter()
        for name, s in d.slots(gs):
            g = gs[name]
            a = d.make(name, g, d.prev.group(name, g), s, 0)
            k = g["n"], g["density"], g["wording"]
            lines = a["question"].splitlines()[3:5]
            first = [
                next(w for w in l.replace(".", " ").split() if w in d.WORDS)
                for l in lines
            ]
            counts[k, first[0] == first[1]] += 1
        self.assertEqual(len(counts), 48)
        self.assertEqual(set(counts.values()), {12})

    def test_identification(self):
        for s in (0, 1):
            for t in (0, 1):
                v = d.infer(dict(order=0), evidence(s, t, {}))
                self.assertEqual(set(v), set(d.OUTS))
                self.assertEqual(set(v.values()), {t})
                v = d.infer(dict(order=0), evidence(s, t, dict(P=-7, Q=4, d=5)))
                for tag in ("factor4", "direct2", "direct4"):
                    self.assertEqual(v[tag], t)
                self.assertEqual(v["factor2"], 1)

    def test_reject_damage(self):
        a = evidence(0, 1, {})
        del a["P1"]
        with self.assertRaises(Exception):
            d.infer(dict(order=0), a)
        with self.assertRaises(Exception):
            gpu.check({"a": {}}, [dict(id="a")])

    def test_group(self):
        g = d.draw(15, 0, 0, 22)
        h = d.prev.group("u034", g)
        self.assertEqual(d.prev.cut(h, g["edges"]) % 2, 1)
        for x in range(2**15):
            self.assertEqual(
                (d.prev.cut(x, g["edges"]) - d.prev.cut(x ^ h, g["edges"])) % 2, 1
            )
