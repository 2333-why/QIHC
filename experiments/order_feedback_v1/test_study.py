"""No network, reference data or model is needed for the protocol checks."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from experiments.semantic_check_v1.test_study import chain, setup
from experiments.semantic_check_v1.audit import enumerate_graph, labels
from . import study as s, audit, design as d, decode


def panel():
    graphs = {}
    for i in range(72):
        n = (15, 20)[(i // 12) % 2]
        graphs[f"h{i:03d}"] = dict(
            n=n, group=d.prev.GROUPS[i // 24], lo=n, edges=chain(n)
        )
    return graphs


class Test(unittest.TestCase):
    def test_design(self):
        gs = panel()
        cs = d.questions(gs)
        d.verify(cs, gs)
        self.assertEqual(len({c["question"].splitlines()[0] for c in cs}), 48)
        for c in cs:
            text = c["question"]
            self.assertNotIn("an selected", text)
            z, queries = (
                decode.decision(text, setup(c["family"]))
                if len(c["variable_names"]) == 15
                else (None, [])
            )
            if z:
                self.assertEqual(len(queries), 2)
                self.assertNotEqual(queries[0], queries[1])
                self.assertIn(text.splitlines()[0], queries[0])
                self.assertNotIn(c["id"], queries[0])
        cs[0]["swap"] = not cs[0]["swap"]
        with self.assertRaises(ValueError):
            d.verify(cs, gs)

    def test_position_intercept(self):
        for preference in [-2, 0, 3]:
            for bias in range(-10, 11):
                scores = [[preference + bias, 0], [bias - preference, 0]]
                for current in ("pair", "star"):
                    for swap in [False, True]:
                        decision = s.choices(current, swap, scores)
                        target = (
                            "pair"
                            if preference > 0
                            else "star" if preference < 0 else current
                        )
                        self.assertEqual(decision["exchange"], target)

    def test_single_order(self):
        for flip in [0, 1]:
            ans = s.choices("star", flip, [[2, 1], [3, 1]])
            self.assertEqual(ans["direct"], ("pair", "star")[flip])
            self.assertEqual(ans["incumbent"], "star")
            self.assertEqual(ans["exchange"], "star")
            self.assertEqual(
                s.choices("pair", flip, [[1, 1], [1, 1]])["incumbent"], "pair"
            )
            self.assertEqual(
                s.choices("star", flip, [[3, 0], [0, 3]])["incumbent"], "pair"
            )
        with self.assertRaises(ValueError):
            s.choices("pair", False, [[float("nan"), 1], [0, 1]])

    def test_costs(self):
        a = [dict(prompt=p, generated=1) for p in [71, 73]]
        for arm, price in zip(
            s.ARMS, [(0, 0), (71, 1), (73, 1), (144, 2), (144, 2)], strict=True
        ):
            self.assertEqual(s.cost(arm, "star", False, a), price)
            self.assertEqual(s.cost(arm, None, False, []), (0, 0))

    def test_ineligible(self):
        self.assertEqual(decode.decision("", None), (None, []))
        data = s.replay(dict.fromkeys(s.ARMS[:-1]), "h000")
        self.assertEqual(data["seeds"], [])
        self.assertEqual(set(data["keys"]), set(s.ARMS[:-1]))

    def test_full_flow(self):
        c = next(
            c
            for c in d.questions(panel())
            if c["family"] == "MDS" and c["graph"] == "h000"
        )
        model = setup("MVC")
        config = dict(offline=True)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(d, "OUT", Path(tmp)),
            patch.object(s, "OUT", Path(tmp)),
            patch.object(d, "config", return_value=config),
        ):
            p = s.frozen.prediction(d.folder(c["lane"]), c)
            s.save(
                p,
                dict(
                    settings=config,
                    case_id=c["id"],
                    prompt_tokens=88,
                    completion_tokens=77,
                    value=dict(model=model),
                ),
            )
            ph = s.digest(p)
            _, _, z, texts = decode.plan(c, ph)
            self.assertEqual(z["current"], "pair")
            f = decode.probe(c)
            s.save(
                f,
                dict(
                    binding=decode.binding(c, ph, "code", texts),
                    responses=[
                        dict(scores=q, prompt=75, generated=1)
                        for q in [[1.0, 2.0], [5.0, 1.0]]
                    ],
                ),
            )
            files = (ph, s.digest(f))
            args = (c, files, "key", "code")
            h = s.decide(args)
            self.assertEqual(h, s.decide(args))
            # A path on 15 vertices needs exactly five closed neighborhoods.
            ref = dict(gold=setup("MDS"), optimum=5)
            row = s.mark((*args, h, ref))
            self.assertEqual(row["arms"]["exchange"]["match"], 1)
            self.assertEqual(row["arms"]["structural"]["match"], 0)
            valid, x, v = labels(enumerate_graph(15, chain()), "MDS")
            record = s.load(s.path(c))
            audit.outcomes(record["data"], row, valid, valid & (x == v))
            row["arms"]["late"]["hits"][0] ^= 1
            with self.assertRaises(ValueError):
                audit.outcomes(record["data"], row, valid, valid & (x == v))
            record["data"]["seeds"] = []
            s.save(s.path(c), record)
            with self.assertRaises(ValueError):
                s.decide(args)

    def test_paired_analyses(self):
        rows = d.questions(panel())
        for r in rows:
            r["arms"] = {
                k: dict(hits=[int(k == "exchange")] * 3, match=int(k == "exchange"))
                for k in s.ARMS
            }
        for cluster in ["graph", "template"]:
            z = s.compare(rows, cluster)
            self.assertEqual(len(z), 6)
            self.assertEqual(z["gain"]["total"], 864)
            self.assertEqual(z["model"]["total"], 288)
            self.assertEqual(z["placement"]["holm"], 1)
            self.assertEqual(z["timing"]["delta"], 1)


if __name__ == "__main__":
    unittest.main()
