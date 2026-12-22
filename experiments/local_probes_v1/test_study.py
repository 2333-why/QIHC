import unittest, tempfile, copy
from pathlib import Path
from unittest.mock import patch
from experiments.structure_ablation_v1.test_study import C, M
from . import study, score, feedback, control


def tie(t, n):
    return [0.0] * n


def proposal(reverse=False):
    alt = copy.deepcopy(M)
    alt["constraints"] = []
    a, b = (alt, M) if reverse else (M, alt)
    return feedback.propose(
        dict(
            a=a,
            b=b,
            questions=[
                dict(x=[0] * 4, y=None, left=int(reverse), right=int(not reverse))
            ],
        )
    )


class Tests(unittest.TestCase):
    def test_add_drop(self):
        for rev in [False, True]:
            p = proposal(rev)
            self.assertEqual(p["add"], int(rev))
            self.assertEqual(p["drop"], int(not rev))
            self.assertEqual(len(p["model"]["constraints"]), int(rev))
        self.assertEqual(len(M["constraints"]), 1)

    def test_objective(self):
        b = copy.deepcopy(M)
        b["objective"]["sense"] = "max"
        q = dict(x=[1, 0, 0, 0], y=[0, 1, 0, 0], left=1, right=0)
        p = feedback.propose(dict(a=M, b=b, questions=[q]))
        self.assertTrue(p["objective"])
        self.assertEqual(p["cards"][0]["answers"], [1, 0])

    def test_cards(self):
        prompts = []

        def rank(t, n):
            prompts.append(t)
            return [0, 1]

        d = feedback.decide(C, proposal(), rank)
        self.assertEqual(d["actions"]["real"], 0)
        self.assertIn("Diagnostics: []", prompts[0])
        for t, v in zip(prompts[2:], ["[0,1]", "[1,0]", "[1,0]", "[0,1]"]):
            self.assertIn('"answers":' + v, t)

    def test_cost(self):
        x = [1, 1, 0, 0]
        p = control.trial(M, x, "toy", 17)
        self.assertEqual(p, control.trial(M, x, "toy", 17))
        self.assertEqual(len(p["cards"]), 4)
        for op in [0, 1, 2, 3, "cycle"]:
            with patch.object(control, "batch", wraps=control.batch) as fn:
                y = control.finish(M, p, "toy", 17, op)
                self.assertEqual(sum(k.args[-1] for k in fn.call_args_list), 192)
                self.assertTrue(all(i in (0, 1) for i in y))

    def test_counterbalance(self):
        x = [1, 1, 0, 0]
        p = control.trial(M, x, "toy", 17)
        prompts = []

        def rank(t, n):
            prompts.append(t)
            return [1, 0, 0, 0]

        d = control.choose(C, M, x, 17, p, rank)
        self.assertEqual(len(prompts), 6)
        self.assertIn('"probe":null', prompts[0])
        self.assertNotEqual(prompts[2], prompts[4])
        self.assertEqual(d["logits"]["real"].count(1), 2)

    def test_fixed_domains(self):
        m = copy.deepcopy(M)
        for v in m["variables"]:
            v["lower"] = 1
        self.assertIsNone(control.trial(m, [1] * 4, "toy", 17))


def smoke():
    m, rows = study.verify()
    h = study.digest(study.PLAN)
    samples = []
    for ds in ("nlco", "dcp"):
        group = [r for r in rows if r["case"]["dataset"] == ds]
        for test in (
            lambda r: r["proposal"] and r["pilots"],
            lambda r: not r["a"],
            lambda r: r["a"] and not r["proposal"],
        ):
            samples.append(next(r for r in group if test(r)))
    with tempfile.TemporaryDirectory() as d, patch.object(study, "OUT", Path(d)):
        for n in (40, 41):
            for r in samples:
                z = study.predict(n, r, tie)
                study.save(
                    study.path(n, "predictions", r),
                    dict(result=z, manifest=h, calls=[], seconds=0),
                )
                for _ in range(2):
                    score.score((n, r, h))
                scores = study.load(study.path(n, "scores", r))["scores"]
                assert scores["real"] == scores["base" if n == 40 else "local"]
            report = score.report(n, m, samples)
            assert not report["complete"]
            print("SMOKE PASSED", n, len(samples))


if __name__ == "__main__":
    smoke()
