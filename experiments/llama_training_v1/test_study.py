"""Configuration checks unrelated to the observed outputs."""

from unittest import TestCase
from .analyze import PAIRS, family
from .data import student, SEED, STAGES, ARMS, prefix


class TestStudy(TestCase):
    def test_order(self):
        self.assertEqual(sum(len(student.schedule(a, SEED)) for a in STAGES), 1350)
        self.assertEqual(
            student.schedule("equal", SEED), student.schedule("guided", SEED)
        )

    def test_comparisons(self):
        rows = [
            dict(
                id=str(i),
                dataset="novel",
                hits=dict(full=[1, 0, 1], local=[0] * 3, raw=[1] * 3),
            )
            for i in range(432)
        ]
        effects = family({a: rows for a in ARMS}, PAIRS)
        self.assertEqual(len(effects), 4)
        self.assertEqual(effects["guided.full-guided.local"]["gains"], 864)
        self.assertAlmostEqual(effects["guided.full-sft.full"]["holm"], 1.0)

    def test_template(self):
        class T:
            def apply_chat_template(
                self, messages, tokenize, add_generation_prompt, enable_thinking
            ):
                assert tokenize and add_generation_prompt and not enable_thinking
                assert messages == [dict(role="user", content="input")]
                return [1, 2, 3]

        self.assertEqual(prefix(T(), "input"), [1, 2, 3])
