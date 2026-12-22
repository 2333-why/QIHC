import unittest, tempfile, copy
from unittest.mock import patch
from pathlib import Path
from experiments.structure_ablation_v1.test_study import M, C
from . import study, score
from .policy import MENU, train_pair, choose, feedback, portfolio
from .study import screen, split, save, load, digest, path, PLAN


def rank(t, n):
    return [0.0] * n


class TestPolicy(unittest.TestCase):
    def test_split(self):
        test = [dict(case=dict(C, dataset="nlco"))]
        with self.assertRaises(ValueError):
            split(
                dict(
                    nlco=[dict(case=dict(C, id="toy__cost_1", question="other"))],
                    dcp=[],
                ),
                test,
            )
        with self.assertRaises(ValueError):
            split(
                dict(nlco=[], dcp=[dict(case=dict(C, id="other", template="t"))]), test
            )

    def test_pair(self):
        gold = copy.deepcopy(M)
        gold["constraints"][0]["rhs"] = 2
        r = train_pair(
            dict(case=C, candidate=M, gold=gold, cards=[dict(x=[1, 0, 0, 0])])
        )
        self.assertEqual(r["labels"], [1, 0])
        self.assertIn('"answers":[1,0]', r["prompts"][0])
        self.assertIn('"answers":[0,1]', r["prompts"][1])
        self.assertEqual(
            feedback(dict(case=C, a=M, b=gold, questions=[]), rank)["actions"][
                "witness"
            ],
            0,
        )

    def test_position_bias(self):
        r = choose(C, M, [0] * 4, 17, rank)
        self.assertEqual(r["choices"]["llm"], "fixed")
        self.assertNotEqual(r["choices"]["shuffled"], "fixed")
        self.assertEqual(
            choose(C, M, [1] * 4, 17, lambda *_: None)["status"], "overflow"
        )

    def test_budget(self):
        e = study.endpoints(M, "pbit", "toy", 17)
        v = portfolio(M, e, "toy", 17)
        self.assertEqual(v, portfolio(M, e, "toy", 17))
        self.assertEqual(tuple(v), MENU)
        self.assertEqual(v["fixed"], e["repaired"])
        with self.assertRaises(ValueError):
            portfolio(M, dict(e, evaluations=2000), "toy", 17)

    def test_screen(self):
        x = [dict(top=["fixed"])] * 4
        self.assertFalse(screen(x)["passed"])
        self.assertTrue(screen(x + [dict(top=["split"])] * 3)["passed"])

    def test_holm(self):
        family = [dict(p=p) for p in (0.02, 0.01, 0.7)]
        score.holm(family)
        self.assertEqual([r["holm"] for r in family], [0.04, 0.03, 0.7])


def smoke():
    m, rows = study.verify()
    samples = []
    for ds in ["nlco", "dcp"]:
        group = [r for r in rows if r["case"]["dataset"] == ds]
        for test in [
            lambda r: r["questions"],
            lambda r: not r["a"],
            lambda r: r["a"] and not r["questions"],
        ]:
            samples.append(next(r for r in group if test(r)))
    with (
        tempfile.TemporaryDirectory() as t,
        patch.object(study, "OUT", Path(t)),
        patch.object(score, "OUT", Path(t)),
    ):
        for r in samples:
            for tag, fn in [("feedback", feedback), ("route", study.route)]:
                save(
                    path(tag, r),
                    dict(
                        result=fn(r, rank), manifest=digest(PLAN), seconds=0, calls=[]
                    ),
                )
            for _ in range(2):
                score.score((r, True, digest(PLAN)))
            v = load(path("scores", r))["scores"]
            assert v["llm"] == v["fixed"] and v["witness"] == v["base"]
        for active in (True, False):
            results = score.report(samples, m, active)
            assert results[38]["nlco"]["contrasts"]["base"]["holm"] == 1.0
        print("SMOKE PASSED", len(samples))


if __name__ == "__main__":
    smoke()
