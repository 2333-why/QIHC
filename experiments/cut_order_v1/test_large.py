from collections import Counter
import tempfile
import unittest
from pathlib import Path
from . import large as l


class Protocol(unittest.TestCase):
    def test_order(self):
        mock = {"p%04d" % i: {} for i in range(l.N)}
        jobs = l.assignments(mock)
        self.assertEqual(len(jobs), 2 * l.N)
        self.assertEqual(
            Counter(j for j, _, _ in jobs), Counter(dict.fromkeys(range(4), 576))
        )
        self.assertEqual(len(set((j, node) for j, node, k in jobs)), l.N)
        names = {f for _, node, k in jobs for _, _, _, f in l.jobs(node, k)}
        self.assertEqual(len(names), 69120)
        controls = {x for pair in l.CONTRASTS.values() for x in pair}
        self.assertEqual(controls, set(l.METHODS))
        self.assertEqual(len(l.CONTRASTS), 9)

    def test_reread(self):
        g = dict(n=6, edges=[[i, j] for i in range(6) for j in range(i + 1, 6)])
        key, meta = l.label(("dry", 8, g))
        n, e = l.graph("dry", g, 8, {key: meta})
        self.assertEqual(n, 48)
        with tempfile.TemporaryDirectory() as td:
            file = Path(td) / "run.json"
            s = "fixed_neutral"
            with self.assertRaises(Exception):
                l.measure(file, "a", n, e, 13, s)
            r = l.measure(file, "a", n, e, 13, s, True)
            self.assertEqual(l.measure(file, "a", n, e, 13, s), r)
            for nonce, seed, name in (
                ("b", 13, s),
                ("a", 14, s),
                ("a", 13, "site_metro"),
            ):
                with self.assertRaises(Exception):
                    l.measure(file, nonce, n, e, seed, name)
        with self.assertRaises(Exception):
            l.graph("dry", g, 8, {key: dict(meta, sha="replaced")})
