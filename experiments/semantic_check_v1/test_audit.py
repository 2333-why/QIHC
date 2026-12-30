"""Checks independent of the formulation and scoring modules."""

import base64
import itertools
import unittest
import zlib

import numpy as np

from .audit import enumerate_graph, labels, verify_path


class VerificationTests(unittest.TestCase):
    def test_all_subsets_of_all_graphs_through_four_vertices(self):
        for n in range(1, 5):
            possible = list(itertools.combinations(range(n), 2))
            for present in itertools.product((False, True), repeat=len(possible)):
                edges = [e for e, use in zip(possible, present) if use]
                table = enumerate_graph(n, edges)
                for kind in ("MVC", "MIS", "MDS", "MAXCUT"):
                    valid, cost, opt = labels(table, kind)
                    vals = []
                    for mask in range(1 << n):
                        x = [(mask >> i) & 1 for i in range(n)]
                        seen = {i for i in range(n) if x[i]}
                        for i, j in edges:
                            if x[i] or x[j]:
                                seen.update([i, j])
                        ok = {
                            "MVC": all(x[i] or x[j] for i, j in edges),
                            "MIS": all(not (x[i] and x[j]) for i, j in edges),
                            "MDS": len(seen) == n,
                            "MAXCUT": True,
                        }[kind]
                        value = (
                            sum(x[i] != x[j] for i, j in edges)
                            if kind == "MAXCUT"
                            else sum(x)
                        )
                        self.assertEqual(
                            (bool(valid[mask]), cost[mask]), (bool(ok), value)
                        )
                        if ok:
                            vals.append(value)
                    self.assertEqual(
                        opt, (min if kind in ("MVC", "MDS") else max)(vals)
                    )

    def test_bad_endpoints_and_coverage_are_rejected(self):
        # Either singleton covers a single edge. The returned pair wastes one bit.
        valid, cost, opt = labels(enumerate_graph(2, [(0, 1)]), "MVC")
        z = np.tile(np.array([1, 3], dtype="<u4"), 1024)
        payload = base64.b64encode(zlib.compress(z.tobytes())).decode("ascii")
        arms = ("structural", "witness", "direct", "late")
        row = dict(
            id="a",
            valid=True,
            arms={
                k: dict(
                    hits=[0] * 3, covered=[1] * 3, feasible=[1] * 3, decision=[3] * 3
                )
                for k in arms
            },
        )
        record = dict(
            data=dict(
                pools={"g": payload},
                seeds=[{k: dict(pool="g", answer=3) for k in arms} for _ in range(3)],
            )
        )

        def run():
            return verify_path(127, row, record, valid, valid & (cost == opt))

        self.assertEqual(run(), (12, 12))
        row["arms"]["late"]["covered"][0] = 0
        self.assertRaises(ValueError, run)
        row["arms"]["late"]["covered"][0] = 1
        row["arms"]["late"]["hits"][0] = 1
        self.assertRaises(ValueError, run)
        row["arms"]["late"]["decision"][0] = 2
        record["data"]["seeds"][0]["late"]["answer"] = 2
        self.assertRaises(ValueError, run)

    def test_either_parse_failure_stays_in_denominator(self):
        a = ("full", "local", "raw", "raw_local")
        row = dict(
            valid=False,
            hits={k: [0] * 3 for k in a},
            feasible={k: [0] * 3 for k in a},
            arms={
                k: {m: [0] * 3 for m in ("online", "draft", "corrected", "oracle")}
                for k in a
            },
        )
        record = dict(
            content=dict(trace=dict(pools={}, choices={k: [None] * 3 for k in a}))
        )
        self.assertEqual(verify_path(125, row, record, None, None), (12, 0))
        b = ("structural", "witness", "direct", "late")
        row = dict(
            valid=False,
            arms={
                k: dict(
                    hits=[0] * 3, covered=[0] * 3, feasible=[0] * 3, decision=[None] * 3
                )
                for k in b
            },
        )
        record = dict(data=dict(pools={}, seeds=[]))
        self.assertEqual(verify_path(127, row, record, None, None), (12, 0))

    def test_bad_graph_is_rejected(self):
        for e in [[(1, 1)], [(0, 1), (0, 1)], [(0, 3)], [(2, 0)]]:
            self.assertRaises(ValueError, enumerate_graph, 3, e)


if __name__ == "__main__":
    unittest.main()
