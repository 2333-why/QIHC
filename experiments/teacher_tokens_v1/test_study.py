import unittest
from collections import Counter
from .study import schedule, step_record, summary


class Recount(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(schedule("sft")[:180], schedule("bridge"))
        self.assertEqual(Counter(schedule("sft")), Counter({j: 3 for j in range(90)}))
        self.assertEqual(schedule("fresh"), schedule("equal"))
        self.assertEqual(
            Counter(schedule("fresh")),
            Counter({j: 2 if j < 90 else 1 for j in range(360)}),
        )
        with self.assertRaises(ValueError):
            schedule("invalid")

    def test_ids_and_reference(self):
        base = step_record(0, "sft", "a", dict(step=0, anchor=1), 8, 3)
        bridge = step_record(0, "bridge", "a", dict(case_id="a", pair=False), 8, 3)
        end = step_record(0, "fresh", "a", dict(case_id="a"), 8, 3)
        self.assertEqual(
            summary([base, bridge, end]),
            dict(steps=3, prompt=24, target=9, student=33, reference=11, forward=44),
        )
        self.assertEqual(
            end,
            step_record(0, "equal", "a", dict(case_id="a", weighted_tokens=0), 8, 3),
        )

    def test_fail_closed(self):
        for stage, log in [
            ("sft", dict(step=1, anchor=1)),
            ("equal", dict(case_id="a", weighted_tokens=2)),
            ("bridge", dict(case_id="a", pair=True)),
            ("fresh", dict(case_id="b")),
        ]:
            with self.assertRaises(ValueError):
                step_record(0, stage, "a", log, 8, 3)
        with self.assertRaises(ValueError):
            step_record(0, "fresh", "a", dict(case_id="a"), 32700, 100)
