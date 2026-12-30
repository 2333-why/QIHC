import hashlib
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from .verify import Tables, index, audit_decision


class Checks(unittest.TestCase):
    def test_checksum_and_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            csv = b"id,value\na,123\nb,45\n"
            (p / "totals.csv").write_bytes(csv)
            (p / "tables.sha256").write_text(
                hashlib.sha256(csv).hexdigest() + "  totals.csv\n", encoding="ascii"
            )
            t = Tables(p)
            self.assertEqual(list(t("totals", id="b")), [dict(id="b", value="45")])
            (p / "totals.csv").write_bytes(csv + b"a,55\n")
            with self.assertRaisesRegex(ValueError, "totals.csv"):
                Tables(p)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                index(t("totals"), "id")

    def test_charge_includes_notes_once_on_each_side(self):
        from .verify import question_charge

        first = dict(
            id="i",
            valid="1",
            family="MVC",
            operation="calculations",
            call="1",
            input_tokens="3",
            output_tokens="6",
            total_tokens="9",
            answer_hit="",
            answer_feasible="",
        )
        final = dict(
            first,
            operation="answer",
            call="2",
            input_tokens="11",
            output_tokens="2",
            total_tokens="13",
            answer_hit="0",
            answer_feasible="1",
        )
        self.assertEqual(
            question_charge("short_notes", [final, first]), (final, (14, 8))
        )
        for change, error in (
            (dict(id="j"), "same answer"),
            (dict(call="3"), "turn number"),
            (dict(input_tokens="6"), "missing notes"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                question_charge("two_turn", [first, {**final, **change}])
        with self.assertRaisesRegex(ValueError, "extra answer"):
            question_charge("short_notes", [{**first, "answer_hit": "1"}, final])
        with self.assertRaisesRegex(ValueError, "answer turns"):
            question_charge("two_turn", [final])

    def test_one_block(self):
        from .faces import witness

        # Two free bits. A sample changes only the first. The second must change.
        r = dict(
            start=3,
            draw=2,
            prior=3,
            answer=1,
            unsampled=2,
            step=1,
            chain=0,
            low=0,
            high=3,
            indices="0 1",
            one_neighbors="0 2",
            zero_neighbors="2 0",
            fixed_edges_cut=1,
            start_cut=3,
            draw_cut=1,
            prior_cut=3,
            record_cut=5,
            best_order_cut=3,
        )
        witness(r, 6, {1, 62})
        for key, val in (
            ("unsampled", 1),
            ("low", 2),
            ("best_order_cut", 5),
            ("answer", 3),
            ("draw_cut", 7),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                witness({**r, key: val}, 6, {1, 62})
        with self.assertRaisesRegex(ValueError, "outside"):
            witness(r, 6, {1, 2, 62})

    def test_non_simple_opening(self):
        from .verify import audit_example

        rows = [dict(id="a", vertex=v, degree="0", neighbors="") for v in range(15)]
        rows[0].update(degree="2", neighbors="1 1")
        with self.assertRaisesRegex(ValueError, "degree"):
            audit_example(lambda name: rows)
        rows[0].update(degree="1", neighbors="1")
        with self.assertRaisesRegex(ValueError, "undirected"):
            audit_example(lambda name: rows)

    def test_semantic_arithmetic(self):
        call = dict(
            n="6", graph="g", family="MDS", parsed="1", eligible="1", template="t"
        )
        ref = dict(n="6", graph="g", family="MDS", optimum="2")
        row = dict(
            **call,
            seed="17",
            target="2",
            solution_int="9",
            cardinality="2",
            feasible="1",
            seen="1",
            hit="1",
            missed="0",
        )
        audit_decision(call, ref, row)
        for key, value in (
            ("solution_int", "70"),
            ("cardinality", "3"),
            ("hit", "0"),
            ("target", "3"),
            ("seen", "0"),
            ("template", "x"),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit_decision(call, ref, {**row, key: value})
        absent = dict(call, parsed="0", eligible="0")
        no_answer = dict(
            row,
            **absent,
            solution_int="",
            cardinality="",
            feasible="0",
            seen="0",
            hit="0",
        )
        audit_decision(absent, ref, no_answer)
        with self.assertRaisesRegex(ValueError, "unparsed"):
            audit_decision(absent, ref, dict(no_answer, solution_int="0"))

    def test_rank_categories(self):
        from .ranks import state, pair

        check = lambda a: state((1, -9), a, 0)
        self.assertEqual(check((0, 60)), "strict")
        self.assertEqual(check((1, -9)), "equal")
        self.assertEqual(check((1, -8)), "open")
        self.assertEqual(state(None, None, 0), "invalid")
        with self.assertRaisesRegex(ValueError, "lower bound"):
            state((1, 0), (0, 1), 1)
        with self.assertRaisesRegex(ValueError, "complete"):
            pair(dict(t_violation="1", t_signed_cost=""), "t")

    def test_zip_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "data.zip"
            with ZipFile(p, "w") as w:
                w.writestr("rows.csv", "a\n1\n")
                w.writestr("tables.sha256", "")
            with self.assertRaisesRegex(ValueError, "inventory"):
                Tables(p)

    def test_flat_names_only(self):
        for name in ("../sample.csv", "a\\sample.csv", "C:sample.csv", "/sample.csv"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                (p / "tables.sha256").write_text(
                    "abc  " + name + "\n", encoding="ascii"
                )
                with self.assertRaisesRegex(ValueError, "component"):
                    Tables(p)


if __name__ == "__main__":
    unittest.main()
