"""Verify the optional out-of-process collector and external time censoring."""

import os, unittest
import numpy as np
from experiments.scale_cut_v1.engines import snapshot
from experiments.scale_cut_v1.study import pin
from .guard import watched, harvest


class MonitorTest(unittest.TestCase):
    def setUp(self):
        pin(8 if os.name == "nt" else min(os.sched_getaffinity(0)))
        self.e = np.array([[0, 1, 1], [1, 2, 1], [0, 2, -1]], np.int32)
        self.x = np.zeros(3, dtype=np.uint8)
        self.caps = [25, 100, 500, 2000]

    def test_optimal(self):
        r = watched("scip", self.e, self.x, 53, self.caps, 0.1)
        self.assertTrue(r["certified"])
        self.assertEqual(r["search"][-1]["v"], 2)
        self.assertEqual(r["ub"], 2)
        self.assertTrue(r["streamed"])
        self.assertEqual(r["thread_stack"], 64 * 1024 * 1024)

    def test_overrun(self):
        event = dict(point=snapshot(2, 98.0, np.array([0, 1, 0], np.uint8)))
        seq = [dict(start=1000.0, prep_ms=12.0), event]
        r = harvest(seq, 1047.0, self.e, self.x, self.caps, 0.1)
        self.assertEqual([p["v"] for p in r["search"]], [0, 2, 2, 2])
        self.assertEqual([p["v"] for p in r["total"]], [0, 0, 2, 2])
        self.assertFalse(r["certified"])
        self.assertIsNone(r["ub"])
        self.assertEqual(r["status"], "EXTERNAL_STOP")
        self.assertRaises(
            ValueError, harvest, seq, 1001.0, self.e, self.x, self.caps, 0.1
        )
        event["point"]["ms"] = 2001
        self.assertRaises(
            ValueError, harvest, seq, 1047.0, self.e, self.x, self.caps, 0.1
        )
