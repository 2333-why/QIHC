import unittest
from .order import recover
from .intervals import compare, holm


class LabelOrder(unittest.TestCase):
    def test_aligned(self):
        # A positive common bias makes both orders prefer their first label.
        labels, k, choices = recover([3.0, 7.0], "pair", 0)
        self.assertEqual(labels, ("pair", "star"))
        self.assertEqual(k, -2.0)
        self.assertEqual(
            choices,
            dict(
                structural="pair",
                incumbent="pair",
                direct="pair",
                exchange="star",
                late="star",
            ),
        )
        self.assertEqual(recover([-1, 3], "pair", 1)[1], k)
        self.assertEqual(recover([-1, 3], "pair", 1)[2]["incumbent"], "star")
        self.assertEqual(recover([0, 0], "star", 0)[2]["exchange"], "star")
        self.assertEqual(recover([0, 0], "star", 0)[2]["direct"], "pair")
        self.assertEqual(recover([0, 0], "star", 0)[2]["incumbent"], "star")
        self.assertRaisesRegex(
            ValueError, "finite", recover, [float("inf"), 1], "star", 0
        )

    def test_prompt_and_token_cost(self):
        from .order import check_call

        a = "At least one endpoint of every link must be selected."
        b = "Every vertex must be selected or have a selected neighbor."

        def question(x, y):
            return f"Request\nGoal\n\nA. {x}\nB. {y}\n\nWhich constraint expresses the request? Answer A or B."

        meta = dict(graph="g", template="0", style="select", family="MDS")
        prompts = dict(
            **meta,
            request="Goal",
            edge_first=question(a, b),
            neighborhood_first=question(b, a),
        )
        call = dict(
            **meta,
            eligible=1,
            parsed=1,
            input=5,
            output=2,
            reversed="1",
            edge_first_logit_A=3,
            edge_first_logit_B=1,
            edge_first_answer="A",
            neighborhood_first_logit_A=5,
            neighborhood_first_logit_B=1,
            neighborhood_first_answer="A",
            edge_first_input=8,
            neighborhood_first_input=9,
            edge_first_choice="pair",
            neighborhood_first_choice="star",
            contrast=-1,
        )
        for arm, rule, words, n in [
            ("structural", "pair", 0, 0),
            ("direct", "star", 9, 1),
            ("incumbent", "pair", 8, 1),
            ("exchange", "star", 17, 2),
            ("late", "star", 17, 2),
        ]:
            call[arm + "_choice"] = rule
            call[arm + "_extra_input"] = words
            call[arm + "_extra_output"] = n
            call[arm + "_match"] = int(rule == "star")
        check_call(call, prompts)
        with self.assertRaisesRegex(ValueError, "exchange"):
            check_call(call, dict(prompts, neighborhood_first=question(a, b)))
        with self.assertRaisesRegex(ValueError, "costs"):
            check_call(dict(call, direct_extra_input=8), prompts)

    def test_repeated_text_and_missing_candidate(self):
        from .order import revision_counts

        common = dict(
            eligible="1",
            structural_choice="pair",
            structural_match="0",
            neighborhood_first_answer="A",
        )
        calls = {
            ("a",): dict(
                common, edge_first_answer="B", incumbent_choice="star", incumbent_match="1"
            ),
            ("b",): dict(
                common, edge_first_answer="A", incumbent_choice="pair", incumbent_match="0"
            ),
        }
        text = {k: dict(edge_first="E first", neighborhood_first="N first") for k in calls}
        paths = {
            "structural": {
                ("a", "1"): dict(hit="0", seen="0"),
                ("a", "2"): dict(hit="0", seen="1"),
                ("b", "1"): dict(hit="1", seen="1"),
            },
            "incumbent": {
                (q, z): dict(hit="1", style="open")
                for q, z in [("a", "1"), ("a", "2"), ("b", "1")]
            },
        }
        result = revision_counts(calls, paths, text)
        self.assertEqual((result["absent"], result["present"]), (1, 1))
        self.assertEqual((result["conflicting"], result["dependent"]), (1, 2))
        self.assertEqual((result["dependent_before"], result["dependent_after"]), (1, 3))
        self.assertEqual((result["fixed"], result["open"]), (1, 2))

    def test_six_tests(self):
        v = {k: [0, 0] for k in range(6)}
        fields = ("gain", "l", "h", "p", "holm")
        ref = {k: dict(zip(fields, (0, 0, 0, 1, 1))) for k in v}
        compare("control", v, ref, fields, n_tests=6)
        with self.assertRaisesRegex(ValueError, "family"):
            compare("wrong size", v, ref, fields)
        self.assertEqual(
            holm(dict(enumerate([0.01, 0.02, 0.04, 0.17, 0.62, 0.8])))[2], 0.16
        )
        ref[3]["holm"] = 0.7
        with self.assertRaisesRegex(ValueError, "control"):
            compare("control", v, ref, fields, n_tests=6)


if __name__ == "__main__":
    unittest.main()
