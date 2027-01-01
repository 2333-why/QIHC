"""Paired estimates including ties, unresolved bounds and zero-credit answers."""

import itertools
import json
import random
import unittest
from . import audit, report, certificate
from .study import WRITERS, TAGS, SCALES, SEEDS
from experiments.paper_evidence_v1.feedback import corrected


class Checks(unittest.TestCase):
    def test_route(self):
        rng = random.Random(27)
        n = 6
        g = dict(n=n, edges=[[i, i + 1] for i in range(n - 1)])
        variables = [dict(name=f"x{i}", lower=0, upper=1) for i in range(n)]
        for _ in range(60):
            m = dict(
                variables=variables,
                logic=[],
                constraints=[],
                objective=dict(
                    sense=rng.choice(["min", "max"]),
                    linear=[rng.randrange(-3, 5) for _ in range(n)],
                    quadratic=[
                        [i, j, rng.choice([-3, -2, -1, 1, 2, 3])]
                        for i, j in itertools.combinations(range(n), 2)
                        if rng.random() < 0.4
                    ],
                ),
            )
            row = dict(program=json.dumps(m), usable=1)
            from experiments.paper_evidence_v1.questions import fields

            raw = fields(m)
            _, post = corrected("for side labels.", raw)
            a, b = audit.signed(row, g)
            self.assertEqual(
                (a, b), (certificate.reward(raw), certificate.reward(post))
            )
            self.assertEqual(audit.deltas(a), certificate.cubic(a))
            self.assertEqual(audit.route(b, g)[1], certificate.normalized(b))

    def test_full_summary(self):
        rng = random.Random(206)
        graphs, stars, ledger = {}, {}, {}
        for n, d, t, i in itertools.product(
            (15, 21, 27), range(2), range(4), range(24)
        ):
            name = f"test{len(graphs):03d}"
            g = graphs[name] = dict(
                n=n, density=d, wording=t, edges=[[j, j + 1] for j in range(n - 1)]
            )
            stars[name] = dict(
                bounds={
                    role: dict(upper=rng.randrange(n) * 1000000)
                    for role in ("sft", "draft")
                },
                changes={tag: dict(before={}, after={}) for tag in WRITERS},
            )
            for k, z, (tag, method) in itertools.product(SCALES, SEEDS, TAGS):
                e = k * len(g["edges"])
                bad = tag == "sft" and i == 2
                ledger[name, k, z, tag, method] = dict(
                    graph=name,
                    k=k,
                    seed=z,
                    writer=tag,
                    arm=method,
                    edges=e,
                    cut=0 if bad else rng.randrange(e + 1),
                    source="invalid" if bad else "original",
                )
        report_out = report.summarize(graphs, stars, list(ledger.values()), [])
        audit.statistics(graphs, ledger, stars, report_out)
        report_out["tests"]["training"]["delta"] += 0.01
        with self.assertRaises(ValueError):
            audit.statistics(graphs, ledger, stars, report_out)
