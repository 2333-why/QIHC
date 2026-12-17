import json
import unittest
from unittest.mock import patch

from . import control, feedback
from .shared import contrast


class ReplayTest(unittest.TestCase):
    def test_exact_and_tied_ranks(self):
        from .audit import exact, ranking

        self.assertEqual(exact(4, 0), 0.125)
        self.assertEqual(exact(0, 0), 1)
        self.assertEqual(ranking([1.0, 0.5], [0.5])["auc"], 0.75)

    def test_fit_and_calibration(self):
        def prompt(n):
            return "Prefix state:\n" + json.dumps(
                dict(
                    solver="pt",
                    n=2,
                    constraints=2,
                    logic=0,
                    violated=n,
                    max_violation=n,
                    total_violation=n,
                    binary=2,
                    active_bounds=0,
                    sense="min",
                )
            )

        ridge = control.fit([dict(prompt=prompt(n), label=n) for n in (0, 1)])
        self.assertGreater(ridge(prompt(1)), ridge(prompt(0)))
        self.assertEqual(control.calibrate([0.1, 0.2], [0, 1])["threshold"], 0.2)
        self.assertLessEqual(control.calibrate([0.2, 0.2], [0, 1])["threshold"], 0.2)
        with self.assertRaises(ValueError):
            control.calibrate([0.3], [0])

    def test_actions(self):
        policies, outcomes, cases = {}, {}, []
        for i in range(3):
            cases.append(dict(dataset="nlco", id=str(i)))
            k = json.dumps(["nlco", str(i), "joint", "pt", 17], separators=(",", ":"))
            policies[k] = (
                dict(
                    raw=0,
                    repair=1,
                    rule=0,
                    original=0,
                    pooled=i,
                    specialist=1,
                    frozen=0,
                    ridge=1,
                )
                if i < 2
                else None
            )
            outcomes[k] = [dict(hit=i == 0), dict(hit=i == 1)]
        v = control.summary(cases, policies, outcomes, "joint", "pt")
        self.assertEqual(v["hits"]["pooled"], 2)
        self.assertEqual(v["random_expected"], 1)
        self.assertEqual(v["valid"], 2)
        self.assertEqual(v["contrasts"]["pooled-repair"]["gained"], 1)

    def test_clusters(self):
        cases = [dict(template="a"), dict(template="a")]
        self.assertEqual(contrast(cases, [0, 1], [1, 0])["ci_pp"], [0, 0])
        with self.assertRaises(ValueError):
            contrast(cases, [1], [0])

    def test_invalid_draft_uses_reviewed_fallback(self):
        def read(path):
            if "rows" in path.parts:
                return dict(
                    records={"a": {"pt/repaired/17": dict(valid=False, hit=False)}},
                    arms=dict(old_anchor="a", feedback="a"),
                )
            if "scores" in path.parts:
                return {"a": {t: dict(hit=False) for t in feedback.TAGS}}
            if "proposal" in path.parts:
                self.fail("invalid draft has no semantic proposal")
            return {
                a: dict(hash="a", valid=False)
                for a in ("F01", "F02", "F03", "F04", "F12", "F13")
            }

        with (
            patch.object(feedback, "load", read),
            patch.object(feedback, "save") as save,
            patch("pathlib.Path.exists", return_value=False),
        ):
            feedback.case(dict(id="ex", dataset="nlco"))
            row = save.call_args.args[1]
            self.assertEqual(row["ids"]["F12pre"], "a")
            self.assertEqual(row["new"], 0)
