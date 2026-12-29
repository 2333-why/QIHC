import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from .storage import audit


def write(p, key, n=20):
    d = p / "predictions"
    d.mkdir(exist_ok=True, parents=True)
    (d / (key + ".json")).write_text(json.dumps(
        dict(prompt_tokens=15, completion_tokens=n, case_id=key)), encoding="utf8")


class Ledger(unittest.TestCase):
    def test_join_retains_actual_overlap(self):
        with TemporaryDirectory() as tmp:
            r = Path(tmp) / "E005-1.95_binary"
            for k in ("case1", "case2"):
                write(r / "llama", k)
                write(r / "llama-tail-v1/batch-20", k)
            _, a = audit(Path(tmp))
            self.assertEqual(a["overlap"], 2)
            (r / "llama-tail-v1/selection.json").write_text(
                '{"imported":["case1"]}', encoding="utf8")
            _, b = audit(Path(tmp))
            self.assertEqual(b["overlap"], 1)
            self.assertEqual(b["unique_llama"], 2)
            self.assertEqual(b["coverage"]["llama"]["output"], 20)

    def test_no_multiple_panels(self):
        with TemporaryDirectory() as tmp:
            for k in ("a", "c"):
                write(Path(tmp) / "E005-1.121_binary32" / k, "id1")
            with self.assertRaises(ValueError):
                audit(Path(tmp))

    def test_invalid_length(self):
        with TemporaryDirectory() as tmp:
            write(Path(tmp) / "E005-1.121_binary32/a", "id1", -1)
            with self.assertRaises(ValueError):
                audit(Path(tmp))
