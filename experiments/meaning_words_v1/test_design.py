"""Unit tests use synthetic graphs and never inspect archived model answers."""

from collections import Counter, defaultdict
import itertools
import string
import unittest

from experiments.meaning_factor_v1.test_design import panel
from . import design as d


class TinyTokenizer:
    def encode(self, w, **kw):
        return [d.LEXICON.index(w)]

    def decode(self, ids):
        return d.LEXICON[ids[0]]

    def apply_chat_template(self, messages, **kw):
        return list(map(ord, messages[0]["content"]))


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gs = panel()
        cls.parent = {c["id"]: c for c in d.old.examples(cls.gs)}
        cls.cs = d.cases(cls.gs, cls.parent)

    def test_style(self):
        forms = set(itertools.chain.from_iterable(d.wording.STYLES))
        self.assertEqual(len(forms), 48)
        for form in forms:
            keys = Counter(x[1] for x in string.Formatter().parse(form))
            self.assertEqual([keys[k] for k in ("a", "b", "g")], [1, 1, 1])
            self.assertTrue(keys["i"] or keys["j"])
            self.assertLess(form.index("{a}"), form.index("{b}"))
            for word in ("a", "b"):
                self.assertIn(" {" + word + "}", form)

    def test_semantics(self):
        for f, g, first, positive in itertools.product(
            range(24), "PQ", range(2), range(2)
        ):
            s = d.render(f, g, first, ("red", "blue"), positive)
            i = first if s.index("red") < s.index("blue") else 1 - first
            self.assertEqual(i, 1 - positive)

    def test_layout(self):
        positions = defaultdict(list)
        for name, slot, f, pi, qi in d.layout(self.gs):
            g = self.gs[name]
            cell = (g["n"], g["density"], g["wording"])
            positions[f].append((cell, slot, pi, qi))
        self.assertEqual(len(positions), 24)
        for rows in positions.values():
            self.assertEqual({r[0] for r in rows}, set(d.old.prior.CELLS))
            self.assertEqual(sorted(r[1] for r in rows), list(range(24)))
            self.assertEqual(
                Counter((k // 12, p, q) for c, k, p, q in rows),
                dict.fromkeys(itertools.product(range(2), repeat=3), 3),
            )

    def test_text(self):
        self.assertEqual(len(self.cs), 2304)
        seen = {}
        first = Counter()
        for c in self.cs:
            item = self.parent[c["source"]]
            lines = c["question"].splitlines()
            self.assertEqual(len(lines), 2)
            if c["arm"] == "given":
                self.assertEqual(lines, item["question"].splitlines()[3:5])
            else:
                for line in lines:
                    self.assertEqual(
                        sum(line.count(" " + w) for w in d.old.states(c)), 2
                    )
                t = int(c["source"] == d.old.prev.label(c["graph"], 1))
                a, b = d.old.states(c)
                u, v = [s.index(" " + a) < s.index(" " + b) for s in lines]
                first[(c["style"], (u != v) == t)] += 1
            key = (c["graph"], c["arm"])
            if key in seen:
                self.assertEqual(Counter(seen[key]), Counter(c["question"]))
                self.assertNotEqual(seen[key], c["question"])
            seen[key] = c["question"]
        self.assertEqual(
            first, dict.fromkeys(itertools.product(range(24), (False, True)), 24)
        )

    def test_encoded(self):
        r = d.encoding(TinyTokenizer(), self.cs)
        self.assertEqual(len(r[1]), 2304)
        self.assertEqual(len(r[2]), (192 + 1152) * 8)
        self.assertEqual(len(r[0]), 14)
        self.assertEqual(d.spec(r)["distinct"], 10752)


if __name__ == "__main__":
    unittest.main()
