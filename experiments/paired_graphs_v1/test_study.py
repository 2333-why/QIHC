import unittest
from unittest.mock import patch
from . import study, panel
from .panel import cohort, timing
from experiments.contract_feedback_v1.projection import project


def square():
    a = dict(n=15, edges=[[j, j + 1] for j in range(14)])
    return [panel.question("t", a, k) for k in panel.FAMILIES]


def row(c, card):
    stats = {"raw": (0, 1), "local": (0, 0), "full": (1, 1)}
    arms = {
        k: dict(online=[a] * 3, oracle=[b] * 3, corrected=[1] * 3)
        for k, (a, b) in stats.items()
    }
    return dict(
        graph="t", family=c["family"], arms=arms, hits={"full": [1] * 3}, optimum=card
    )


class Test(unittest.TestCase):
    def test_request(self):
        cs = square()
        with patch.object(panel, "N", 1):
            self.assertEqual(panel.check(cs), ["t"])
            cs[0]["question"] += " "
            with self.assertRaises(ValueError):
                panel.check(cs)

    def test_model(self):
        for c in square():
            m = cohort.graph_model(
                c["family"], 15, dict(pairs=[[j, j + 1] for j in range(14)])
            )
            self.assertEqual(project(c["question"], m)[0], m)

    def test_common_seed(self):
        c = square()[-1]
        m = cohort.graph_model(
            c["family"], 15, dict(pairs=[[j, j + 1] for j in range(14)])
        )
        m["objective"]["linear"][2] = 0
        view = dict(c, id=c["graph"])
        z = study.replay.choose(view, m)
        data = timing.capture(view, m, z)
        self.assertEqual(len(data["pools"]), 12)
        self.assertEqual(data["kind"], "sym")

    def test_roles(self):
        cs = square()
        rows = [row(c, k) for c, k in zip(cs, [3, 3, 1, 20], strict=True)]
        tests, bounds = study.aggregate(rows, ["t"])
        self.assertEqual(bounds, [dict(graph="t", ceiling=6, actual=9)])
        self.assertEqual(
            [tests[k]["delta"] for k in ("feedback", "guidance", "upper", "late")],
            [1, 1, 1, 0],
        )
        self.assertEqual(len(tests), 4)
        with self.assertRaises(ValueError):
            study.aggregate(rows[:-1], ["t"])
        with self.assertRaises(ValueError):
            study.aggregate([rows[0]] * 4, ["t"])

    def test_ceiling(self):
        cs = square()
        for cards, exp in [([5, 5, 5, 4], 9), ([5, 2, 3, 3], 3)]:
            _, b = study.aggregate(
                [row(c, k) for c, k in zip(cs, cards, strict=True)], ["t"]
            )
            self.assertEqual(b[0]["ceiling"], exp)
