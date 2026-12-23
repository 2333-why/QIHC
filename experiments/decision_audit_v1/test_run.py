from unittest import TestCase
from copy import deepcopy
from experiments.structure_ablation_v1.test_study import M
from .policies import agreement, vote, restrict, schedule, staged
from .run import score, summarize, TESTS


class TestStudy(TestCase):
    def test_agree(self):
        a = dict(witness=1, text=1, swapped=0)
        self.assertEqual(
            agreement(a, dict(a, text=0)), dict(witness=1, text=0, swapped=0)
        )

    def test_vote(self):
        b = deepcopy(M)
        b["constraints"] = []
        r = dict(
            a=M,
            b=b,
            proposal=dict(model=b, cards=[dict(x=[0] * 4, y=None, answers=[0, 1])]),
        )
        x, y = deepcopy(b), deepcopy(b)
        x["objective"]["linear"][0] = 7
        y["objective"]["linear"][0] = 9
        self.assertEqual(vote(r, [b, x, x])["use"], 0)
        self.assertEqual(vote(r, [b, x, y])["use"], 1)

    def test_route(self):
        q = restrict(dict(status="ranked", logits=[2, 6, 7, 9, 3]), "toy", 17)
        self.assertEqual(q["select"], "split")
        self.assertEqual(q["flip"], "fixed")
        self.assertEqual(restrict(None, "toy", 17)["select"], "fixed")

    def test_budget(self):
        self.assertEqual(1792 + 64 + 32 * len(schedule(3)), 2048)
        self.assertEqual(schedule(1)[2:], schedule(3)[2:])
        self.assertEqual(staged(dict(pilots={}), 17, None), {})

    def test_scoring(self):
        zero = [[0, 0, 0]] * 3
        hit = [[1, 1, 0]] * 3
        y = dict(
            original=dict(base=zero, alternate=hit, witness=zero),
            routes=dict(witness=zero),
        )
        r = score((42, {}, dict(witness=1, text=0, swapped=0), y))
        self.assertEqual(summarize(42, [dict(id="t")], [r])["counts"]["real"][0], 3)
        self.assertTrue(set(TESTS[42]) <= set(r))
