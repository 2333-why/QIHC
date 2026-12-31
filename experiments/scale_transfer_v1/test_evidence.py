"""Small independent checks on what is sent with the paper."""

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from .audit import Source, evaluate, public_file, sha, generate, certificate_ok
from .export import Tables, mask_key
from .graphs import lift


class Evidence(unittest.TestCase):
    def test_certificate(self):
        self.assertTrue(certificate_ok("highs", 2000.0, "28.999999999999996", 29))
        self.assertFalse(certificate_ok("highs", 2000.000001, 29, 29))
        self.assertFalse(certificate_ok("highs", 1400, 29.00001, 29))
        self.assertFalse(certificate_ok("heat", 14, 29, 29))
        self.assertFalse(certificate_ok("cp", 14, float("nan"), 29))

    def test_mask(self):
        e = np.array([[0, 1, 1], [1, 2, 2], [0, 2, 1]], np.int32).T
        self.assertEqual(evaluate(bytes([2]), 3, e, True), (3, 2, 2))
        e[2, 1] = -1
        self.assertEqual(evaluate(bytes([2]), 3, e, False), (0, 0, 1))
        self.assertRaises(ValueError, evaluate, bytes([10]), 3, e, False)
        with TemporaryDirectory() as temp, ExitStack() as stack:
            tables = Tables(Path(temp), stack)
            self.assertEqual(tables.save_mask("02"), mask_key("02"))
            tables.save_mask("02")
            tables.save_mask("03")
            stack.close()
            self.assertEqual(len(list(Source(temp).rows("scale_decisions"))), 2)

    def test_public(self):
        with TemporaryDirectory() as temp:
            p = Path(temp) / "G1"
            p.write_bytes(b"3 2\n3 2 -1\n2 1 1\n")
            x = sha(p.read_bytes())
            self.assertEqual(public_file(p, x, 3, 2).tolist(), [[0, 1, 1], [1, 2, -1]])
            self.assertRaises(ValueError, public_file, p, "0" * 64, 3, 2)

    def test_lift(self):
        n, e = lift("q", dict(n=3, edges=[[0, 1, 1], [0, 2, 2]]), 4)
        row = dict(
            instance="qx4",
            template="q",
            copies=4,
            vertices=n,
            edges=8,
            negative=0,
            source="lift",
            graph_sha256=sha(e.astype("<i4").tobytes()),
        )
        base = {"q": (3, 2, {(0, 1): 1, (0, 2): 2})}
        links = {"qx4": {(0, 1): e[:4, 1] % 4, (0, 2): e[4:, 1] % 4}}
        a, opt = generate(row, None, base, links)
        self.assertEqual(opt, 8)
        np.testing.assert_array_equal(a.T, e)
        links["qx4"][0, 1] = links["qx4"][0, 1][::-1]
        self.assertRaises(ValueError, generate, row, None, base, links)
