"""Exercise the independent parser and statistics with exact and deliberately wrong answers."""

import itertools
import unittest

from . import design as d, audit, report, study
from .test_design import panel, evidence


class Scoring(unittest.TestCase):
    def test_count(self):
        for n in (1, 3, 7, 9):
            e = [
                (u, v)
                for u, v in itertools.combinations(range(n), 2)
                if (7 * u + 11 * v) % 3 == 0
            ]
            scores = [audit.objective(v, e) for v in range(2**n)]
            self.assertEqual(
                audit.optimum(n, e), (max(scores), scores.count(max(scores)))
            )

    def test_language(self):
        for c in d.examples(panel()):
            _, t, first, words, _ = audit.interpret(c["question"])
            self.assertEqual(d.prev.label(c["graph"], t), c["id"])
            self.assertEqual(list(d.states(c)), words)
            scores = evidence(0, t, dict(P=6, Q=-3, d=1))
            pred = {tag: {a: dict(logits=scores[a]) for a in d.QUERY} for tag in d.TAGS}
            guesses = study.infer(c, pred)
            self.assertEqual(guesses["first"], first)
            self.assertEqual(guesses["factor4"], t)
            q = {}
            r = dict(c, full_prompt=5, full_output=4)
            for code in d.QUERY:
                prompt, labels = d.query(c, code)
                v = q[code] = dict(
                    content=prompt,
                    left=labels[0],
                    right=labels[1],
                    prompt=3,
                    output="1",
                )
                for tag in d.TAGS:
                    v[tag + "_left"], v[tag + "_right"] = scores[code]
            for k, arr in report.COSTS.items():
                r[k + "_prompt"] = 3 * len(arr)
                r[k + "_output"] = len(arr)
            r.update({k + "_bit": x for k, x in guesses.items()})
            self.assertEqual(audit.readouts(r, q, words, first), guesses)
        r["factor4_bit"] ^= 1
        with self.assertRaises(ValueError):
            audit.readouts(r, q, words, first)

    def test_statistics(self):
        import numpy as np

        gs = panel()
        prompts = []
        trials = []
        by = {}
        scores = {a: np.zeros((576, 2, 16), int) for a in audit.ALL}
        for j, k in enumerate(sorted(gs)):
            by[k] = {}
            for t in (0, 1):
                r = dict(
                    graph=k,
                    opposite=t,
                    full_prompt=30,
                    full_output=14 + t,
                    parsed=1,
                    usable=1,
                    equivalent=1,
                )
                for m in d.OUTS:
                    r[m + "_prompt"] = j % 4 + 10
                    r[m + "_output"] = len(report.COSTS[m])
                for m in audit.SYSTEMS:
                    r[m + "_bit"] = (
                        (t ^ (j % 2))
                        if m == "first"
                        else (t if m in ("factor4", "factor2") else 0)
                    )
                prompts.append(r)
                by[k][t] = r
                for i, z in enumerate(d.SEEDS):
                    tr = dict(graph=k, opposite=t, seed=z)
                    for a in audit.ALL:
                        hit = int(
                            i > 1 and (a not in audit.SYSTEMS or r[a + "_bit"] == t)
                        )
                        tr[a + "_hit"] = scores[a][j, t, i] = hit
                    trials.append(tr)
        rep = report.summary(gs, prompts, trials)
        audit.verify_stats(gs, by, scores, rep)
        rep["cost"]["factor2"]["output"] += 1
        with self.assertRaises(ValueError):
            audit.verify_stats(gs, by, scores, rep)
