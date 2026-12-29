import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
from qihc.experiment_runtime.storage import save, load, digest
from . import study as s


class Shard(unittest.TestCase):
    def test_order(self):
        cs = [dict(id=str(i)) for i in range(504)]
        ids = [list(range(i % 7 + 1)) for i in range(504)]
        expected = sorted(range(504), key=lambda i: (len(ids[i]), str(i)))
        blocks = s.ordered(cs, ids)
        self.assertEqual([i for b in blocks for i in b], expected)
        self.assertTrue(all(len(b) == 24 for b in blocks))
        with self.assertRaises(ValueError):
            s.ordered(cs[:-1], ids)

    def test_no_early_write_and_first_wins(self):
        with (
            TemporaryDirectory() as root,
            patch.object(s, "MAIN", Path(root) / "main"),
            patch.object(s, "AUX", Path(root) / "tail"),
        ):
            plan = dict(
                batches=[["a"], ["b", "c"]],
                settings={"tag": "llama"},
                tail=[1],
                code=digest(Path(s.__file__)),
            )
            save(s.AUX / "plan.json", plan)

            def write(folder, name, answer):
                p = s.prediction(folder, dict(id=name))
                save(
                    p,
                    dict(
                        settings=plan["settings"],
                        case_id=name,
                        batch_size=24,
                        device="NVIDIA H200",
                        value=answer,
                    ),
                )
                return digest(p)

            write(s.MAIN, "a", 1)
            keep = write(s.MAIN, "b", 2)
            paths = {k: write(s.part(1), k, 3) for k in ["b", "c"]}
            with (
                patch.object(
                    s, "verify", return_value=(None, [dict(id=i) for i in "abc"], None)
                ),
                patch.object(s, "settings", return_value=plan["settings"]),
            ):
                with self.assertRaises(ValueError):
                    s.join()
                self.assertFalse(s.prediction(s.MAIN, dict(id="c")).exists())
                save(
                    s.part(1) / "predictions/frozen.json",
                    dict(settings=plan["settings"], hashes=paths),
                )
                s.join()
                self.assertEqual(digest(s.prediction(s.MAIN, dict(id="b"))), keep)
                self.assertEqual(load(s.AUX / "selection.json")["different"], 1)
                self.assertEqual(load(s.AUX / "selection.json")["imported"], ["c"])
                self.assertEqual(
                    load(s.MAIN / "predictions/frozen.json")["hashes"]["c"], paths["c"]
                )

    def test_reject_mismatched_settings(self):
        with TemporaryDirectory() as root:
            p = Path(root) / "prediction.json"
            save(p, dict(case_id="a", settings=42))
            with self.assertRaises(ValueError):
                s.choose(dict(batches=[["a"]], settings=43), {}, dict(a=p))
