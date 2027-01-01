"""Exercise the complete summary without reading any model predictions or trial scores."""

from itertools import product
from unittest import TestCase
from unittest.mock import patch
import io

import numpy as np
from qihc.experiment_runtime.paired_audit import check_equal
from . import report as r, audit as a


class Joint(TestCase):
    def test_names(self):
        self.assertEqual(set(r.VIEWS), set(a.SYSTEMS))
        self.assertEqual(r.SEEDS, a.SEEDS)

    def test_both(self):
        self.assertEqual(
            r.strict(np.array([[1, 1, 0], [2, 1, 1], [1, 0, -1]]))["all_seeds"], 1
        )
        d = np.array([[0, 0, 0], [0, 0, 0]])
        check_equal(r.strict(d), a.victories(d), "zero")

    def test_motion(self):
        g = {"n": 5, "edges": [[0, 1], [0, 2], [0, 3], [1, 4], [2, 3], [3, 4]]}
        name = "dev"
        pair = {
            u: dict(group="1", optimum="5", **{x + "_bit": str(u) for x in a.SYSTEMS})
            for u in (0, 1)
        }
        pair[1]["blind_bit"] = "0"
        with patch.object(r, "K", 32), patch.object(a, "K", 32):
            context = a.geometry(name, g, pair)
            left, right, h, _, params = context
            n, e = r.lift.make(name, g, 32)
            bits, metrics = r.metric(name, g, {(name, 0): (1, 5, {})}, e)
            self.assertTrue(np.array_equal(h, bits))
            self.assertEqual(metrics["ignore2"], params["ignore2"])
            y = np.random.default_rng(55).integers(0, 2, n, dtype=np.uint8)
            score = r.objective(y, e)
            alt = r.objective(y ^ h, e)
            entry = dict(
                **params,
                complete=score,
                order=score,
                sample=score,
                toggled=alt,
                crossed_boundary=(score + 3 * 32 - alt) // 2,
                offset_bytes=0,
                **{x + "_2": 2 * score for x in a.SYSTEMS},
            )
            entry["blind_2"] = score + alt
            raw = np.packbits(y, bitorder="little").tobytes() * 3
            answer = a.decode(io.BytesIO(raw), n, entry, left, right)
            a.grade(context, pair, entry, answer)
            entry["factor4_2"] += 1
            with self.assertRaises(ValueError):
                a.grade(context, pair, entry, answer)
            with self.assertRaises(ValueError):
                a.decode(io.BytesIO(raw[:-1]), n, entry, left, right)

    def test_scores(self):
        graphs = {}
        rows = []
        k = r.K
        for i, (n, d, w, j) in enumerate(
            product([15, 21, 27], range(2), range(4), range(24))
        ):
            name = f"example{i:04}"
            graphs[name] = dict(n=n, density=d, wording=w)
            for seed in r.SEEDS:
                v = n * k - k + (i + seed) % 19
                row = dict(
                    graph=name,
                    n=n * k,
                    m=n * k,
                    seed=seed,
                    sample=v - 3,
                    order=v - 1,
                    complete=v,
                    warm=v - 7,
                    start=v - 5,
                    vertices=n,
                    small=n - 1,
                    b=3,
                    within=n - 4,
                    order_sum=125 * (v - 1),
                    complete_sum=125 * v,
                    ignore2=(2 * n - 3) * k,
                    copy2=(2 * n - 2) * k,
                    toggled=v - 20,
                )
                row.update(
                    {
                        x
                        + "_2": 2 * v
                        - (2 * k if x == "blind" else ((seed + i + u) % 3) * 20)
                        for u, x in enumerate(a.SYSTEMS)
                    }
                )
                rows.append(row)
        stats = r.summary(graphs, rows)
        check_equal(stats, a.independent_summary(rows, graphs), "joint")
        self.assertLess(stats["totals"]["blind"], stats["totals"]["blind_bound"])
