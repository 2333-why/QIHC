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
