import json
import tempfile
import unittest
from pathlib import Path

from experiments.meaning_joint_v1 import verify_traces as alt
from experiments.meaning_joint_v1 import study as prior
from . import replay as s


class Confirmation(unittest.TestCase):
    def setUp(self):
        self.name = "dry"
        self.g = s.d.wire(self.name, s.d.draw((15, 1, 2), 159))
        self.c = s.d.original.question(self.name, self.g)
        self.item, self.compiled = s.formulation("compiler", self.c, self.g, None)

    def test_invariance(self):
        r = s.simulate(self.name, 97, dict(fresh=self.compiled, sft=None))
        self.assertEqual(set(r), {"fresh"})
        x = r["fresh"]
        a, b, y, z = self.compiled
        old = [
            prior.record(self.name, 97, k, l, {})
            for k, l in ((a, a), (b, b), (y, z), (z, y))
        ]
        u, v, w, t = old
        self.assertEqual(
            [x[f] for f in s.COMMON], [u[0], v[0], w[0], t[0], w[2], t[2], w[1], t[1]]
        )
        self.assertEqual([d[3] for d in old], x["streams"])
        mask = [self.g["edges"][j] for j in self.g["mixed"]]
        self.item["usable"] = "1"
        a, b, y, z = alt.models(self.item, mask, 15)
        self.assertEqual(
            tuple(old),
            tuple(
                alt.simulate(self.name, 97, k, l)
                for k, l in ((a, a), (b, b), (y, z), (z, y))
            ),
        )

    def test_split(self):
        def result(j):
            return [[(0, 0), (6, 10 * j + i), (6, 10 * j + i + 4)] for i in (0, 1)]

        for first in (0, 1):
            for t in (0, 1):
                runs = [result(0), result(1)]
                self.assertEqual(s.split(runs, first, t), 10 * first + int(t != first))
                runs[1 - first][int(t == first)][2] = (5, 55)
                self.assertEqual(s.split(runs, first, t), 55)

    def test_invalid(self):
        p = dict(
            value=dict(raw="malformed", model=None),
            prompt_tokens=200,
            completion_tokens=1,
        )
        meta, prog = s.formulation("sft", self.c, self.g, p)
        self.assertEqual(meta["usable"], 0)
        self.assertIsNone(prog)

    def test_resumption(self):
        ms = {"compiler": self.compiled}
        values = [s.simulate(self.name, i, ms) for i in s.SEEDS]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "v.json"
            s.save(p, dict(values=values, binding="a", check=s.value_digest(values)))
            self.assertEqual(s.inspect(p, "a", ms), values)
            with self.assertRaises(Exception):
                s.inspect(p, "b", ms)
            values[0]["compiler"]["early0"] = 1 << 15
            p.write_text(
                json.dumps(
                    dict(values=values, binding="a", check=s.value_digest(values))
                )
            )
            with self.assertRaises(Exception):
                s.inspect(p, "a", ms)
