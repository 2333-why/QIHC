import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock

from . import study as m


class ResumeTest(unittest.TestCase):
    def test_order_then_identifier(self):
        cases = [{"id": i} for i in ("y", "x", "z", "a")]
        self.assertEqual(m.blocks_for(cases, [4, 4, 2, 5], 2), [["z", "x"], ["y", "a"]])

    def test_hole_at_original_batch(self):
        batches = [[1, 2], [3, 4], [5, 6]]
        self.assertEqual(m.missing_batches(batches, [1, 2, 5, 6]), [1])
        for invalid in ([1], [7]):
            with self.assertRaises(ValueError):
                m.missing_batches(batches, invalid)

    def test_idempotent_copy(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            sha = m.sealed(a, {"x": 1})
            for _ in range(2):
                m.stage(a, b, sha)
            self.assertEqual(m.digest(b), sha)
            b.write_text("{}", encoding="utf8")
            with self.assertRaises(ValueError):
                m.stage(a, b, sha)
            with self.assertRaises(ValueError):
                m.stage(a, a, sha)
            self.assertEqual(m.digest(a), sha)

    def test_duplicate_source(self):
        with self.assertRaises(ValueError):
            row = {"id": "a", "sha": "a"}
            m.seed_files("llama", {"llama": [row], "llama_tail": [row]})

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        for key, v in (("ROOT", d), ("DEST", d / "dest"), ("LEDGER", d / "ledger")):
            p = patch.object(m, key, v)
            p.start()
            self.addCleanup(p.stop)
        p = patch.object(m, "LOCK", m.sealed(m.LEDGER, {t: [] for t in (*m.LANES, "llama_tail")}))
        p.start()
        self.addCleanup(p.stop)
        m.sealed(m.DEST / "ready.json", {"ledger": m.LOCK, "code": m.digest(Path(m.__file__))})

    def test_no_score_without_freeze(self):
        for lane in m.LANES:
            with self.assertRaisesRegex(ValueError, "partial scoring"):
                m.route("score", lane)
        for group in ("llama", "q32"):
            with self.assertRaisesRegex(ValueError, "missing full"):
                m.route("summarize", group)

    def test_window_and_immutable_scope(self):
        for tag in ("a", "qwen4", "qwen25"):
            with self.assertRaisesRegex(ValueError, "complete lane"):
                m.route("gpu", tag, int(time.time())+80)
        with self.assertRaisesRegex(ValueError, "job window"):
            m.route("gpu", "c", 0)

    def test_output_isolation_without_gpu(self):
        old = m.infer.OUT, m.q32.OUT, m.analyze.OUT, m.base.STOP
        deadline = int(time.time()) + 60
        torch = Mock()
        torch.cuda.get_device_name.return_value = "NVIDIA H200"

        def inspect(tag):
            self.assertEqual((m.infer.OUT, m.q32.OUT, m.analyze.OUT), (m.DEST,)*3)
            self.assertEqual(m.base.STOP, deadline)
            self.assertNotIn(tag, m.REPORTS)
            return "new workspace"

        with (patch.dict(sys.modules, torch=torch), patch.object(m.infer, "run", inspect),
              patch.object(m.q32, "gpu", inspect)):
            for t in m.LANES:
                self.assertEqual(m.route("gpu", t, deadline), "new workspace")
                self.assertEqual((m.infer.OUT, m.q32.OUT, m.analyze.OUT, m.base.STOP), old)
