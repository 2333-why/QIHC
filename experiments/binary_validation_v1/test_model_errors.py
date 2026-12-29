from unittest import TestCase
from .model_errors import describe


def draft(lin=1, terms=(1,)):
    return dict(variables=[dict(name="x", lower=0, upper=1)],
                objective=dict(sense="max", linear=[lin], quadratic=[]),
                constraints=[dict(a=[1], op="<=", rhs=a) for a in terms], logic=[])


class Errors(TestCase):
    def test_multiplicity(self):
        u = describe(draft(terms=(1, 1)), draft())
        self.assertEqual((u["missing"], u["extra_terms"], u["exact"]), (0, 1, 0))

    def test_missing(self):
        u = describe(draft(terms=()), draft())
        self.assertEqual((u["objective"], u["rows"], u["missing"]), (1, 0, 1))

    def test_objective(self):
        u = describe(draft(-1), draft())
        self.assertEqual((u["objective"], u["rows"], u["missing"]), (0, 1, 0))
        self.assertEqual(describe(None, draft())["parsed"], 0)
