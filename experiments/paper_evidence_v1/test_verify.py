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
