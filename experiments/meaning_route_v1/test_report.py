"""Cross-check calibration, split budgets and public data on artificial decisions."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from . import report as r, audit as a, design as d
from qihc.experiment_runtime.paired_audit import check_equal


def artificial():
    gs = d.graphs()
    ports, cases = d.cases(gs)
    data = {}
    rng = np.random.default_rng(911)
    for tag in d.TAGS:
        v = data[tag] = {}
        for c in cases:
            v[c["id"]] = {}
            for q in d.QUERY:
                prompt, labels = d.query(c, q)
                v[c["id"]][q] = dict(
                    tokens=len(prompt), logits=rng.normal(size=2).tolist()
                )
    return gs, ports, data


def feasible_counts(rng, m, b):
    # Both readers must choose from the very same assignments.
    table = np.zeros((3, 2, 2, 2, 2), int)
    for mode, h in np.ndindex(3, 2):
        inside = rng.integers(0, m - b + 1, 9)
        toggled = rng.integers(0, b + 1, 9)
        pool = np.stack([inside + toggled, inside + b - toggled], axis=1)
        pool[0] = [0, b]
        for t in (0, 1):
            table[mode, t, 0, h] = pool[np.argmax(pool[:4, t])]
            table[mode, t, 1, h] = pool[np.argmax(pool[:, t])]
    return table


class Compare(unittest.TestCase):
    def test_counters(self):
        rng = np.random.default_rng(71)
        for j in range(50):
            pred = [{k: int(rng.integers(2)) for k in a.SYSTEMS} for _ in range(2)]
            for v in pred:
                v["blind"] = 0
            nums = feasible_counts(rng, 101, 44)
            q = {ix: tuple(map(int, nums[ix])) for ix in np.ndindex(3, 2, 2, 2)}
            self.assertEqual(
                a.secondary(q, pred, 101, 44), r.compare(nums, pred, 101, 44)
            )

    def test_split(self):
        q = np.zeros((3, 2, 2, 2, 2), int)
        q[:, 0, 1, :, 0] = [[40, 50], [10, 30], [15, 20]]
        q[:, 1, 1, :, 1] = [[20, 10], [50, 30], [20, 20]]
        pred = [{k: t for k in r.READERS} for t in (0, 1)]
        pred[1]["blind"] = 0
        out = r.compare(q, pred, 100, 50)
        self.assertEqual(out["known"], 200)
        self.assertEqual(out["fixed"], 160)
        self.assertEqual(out["halves"], 170)
        self.assertEqual(out["late"], 170)
        self.assertEqual(out["blind_bound"], 300)

    def test_full_panel(self):
        gs, ports, raw = artificial()
        a.check_cycles(gs, ports)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(r, "OUT", Path(tmp)),
            patch.object(r, "source", return_value=raw),
        ):
            pairs = r.linguistic(gs)
            f = Path(tmp) / "mock.zip"
            with ZipFile(f, "w") as z:
                z.write(Path(tmp) / "queries.csv", "queries.csv")
            with ZipFile(f) as z:
                guesses, accuracy, fees = a.unpack_queries(z, gs, ports)
        for g, v in pairs.items():
            self.assertEqual([u[0] for u in v], guesses[g])
        rng = np.random.default_rng(156)
        rows = []
        results = []
        for name, g in sorted(gs.items()):
            n = g["n"] * a.K
            m = len(g["edges"]) * a.K
            b = len(ports[name]["changed"]) * a.K
            for seed in a.SEEDS:
                q = feasible_counts(rng, m, b)
                outcome = r.compare(q, guesses[name], m, b)
                results.append((n, m, outcome))
                rows.append(
                    dict(
                        graph=name,
                        n=n,
                        m=m,
                        rows=385,
                        seed=seed,
                        **{k + "_4": v for k, v in outcome.items()},
                    )
                )
        stats = r.summary(gs, pairs, rows)
        check_equal(
            stats,
            a.statistics(gs, results, len(rows) * 384 * 24, accuracy, fees),
            "test",
        )

    def test_vectors(self):
        import io
        from . import study as s

        e = np.array(
            [(0, 1, -1), (0, 2, 1), (1, 2, -1), (3, 4, -1), (3, 5, 1)], np.int32
        )
        n = 10
        log, bits = s.run_trial(n, e, 8265)
        points = s.validate(n, e, log, bits)

        def run(raw):
            entries = []
            for z in range(3):
                _, events = s.events(log[z], 3)
                for t, v, h in np.ndindex(2, 2, 2):
                    a0, a1 = points[z, t, v, h]
                    step, lane = events[t, v, h]
                    entries.append(
                        dict(
                            graph="dev",
                            law=z,
                            reader=t,
                            complete=v,
                            half=h,
                            row=step,
                            lane=lane,
                            seed=7,
                            same=a0,
                            opposite=a1,
                            offset=2 * len(entries),
                        )
                    )
            return a.inspect(
                log,
                io.BytesIO(raw),
                iter(entries),
                e[:, 0],
                e[:, 1],
                (e[:, 2] < 0).astype(np.uint8),
                "dev",
                n,
                7,
            )

        scores = run(bits.tobytes())
        self.assertTrue(all(tuple(points[k]) == v for k, v in scores.items()))
        with self.assertRaises(ValueError):
            run(bits.tobytes()[:-1])
        with self.assertRaises(ValueError):
            damaged = bits.copy()
            damaged[0, 0, 0, 0, -1] |= 128
            run(damaged.tobytes())

    def test_bad_cycle(self):
        gs = d.graphs()
        ports, _ = d.cases(gs)
        ports["u000"]["cycle"].pop()
        with self.assertRaises(ValueError):
            a.check_cycles(gs, ports)
