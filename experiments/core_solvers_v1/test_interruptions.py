from .interruptions import source_events, SEEDS
import unittest


def step(i):
    return f"2027-01-02T01:36:21+08:00 2 {1+i//3} 144 {6*(i+1)}"


class Logs(unittest.TestCase):
    def test_resume(self):
        names = list(range(144))
        early = "ValueError: cp early stop at 491.168 ms"
        log = ["Invocation 0", early, "Invocation 1"]
        log += [step(i) for i in range(5)] + [early, "Invocation 2"]
        log += [step(i) for i in range(432)] + ["FINISHED 2 x"]
        items, done = source_events(log, 2, names, "t")
        self.assertEqual(done, 1)
        self.assertEqual(
            [(r["graph"], r["seed"]) for r in items], [(0, SEEDS[0]), (1, SEEDS[2])]
        )

    def test_errors(self):
        for commands in [
            [step(2)],
            [step(0)],
            ["RuntimeError: broken pipe"],
            ["ValueError: cp early stop at 500 ms"],
        ]:
            with self.assertRaises(ValueError):
                source_events(commands, 2, range(144), "t")


class Schedule(unittest.TestCase):
    def test_linked_dispatch(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from . import interruptions as diag

        with TemporaryDirectory() as folder:
            root = Path(folder)
            plan = root / "core" / "plan.json"
            prior = root / "E005-1.145_profile" / "plan.json"
            plan.parent.mkdir()
            prior.parent.mkdir()
            prior.write_text(json.dumps({"dispatch": {"g": 2}}))
            pin = diag.sha(prior)
            plan.write_text(json.dumps({"upstream": pin}))
            with patch.object(diag, "FROZEN", diag.sha(plan)):
                self.assertEqual(diag.schedule(plan), (pin, {"g": 2}))
                self.assertEqual(diag.schedule(plan, prior), (pin, {"g": 2}))
                prior.write_text(json.dumps({"dispatch": {"h": 1}}))
                with self.assertRaises(ValueError):
                    diag.schedule(plan)
                plan.write_text(json.dumps({"upstream": diag.sha(prior)}))
                with self.assertRaises(ValueError):
                    diag.schedule(plan)
