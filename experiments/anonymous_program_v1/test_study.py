import json
from itertools import product
import unittest
import numpy as np
from . import kernel, study as st


def tiny():
    return dict(
        variables=[dict(name="secret-" + str(i), lower=0, upper=1) for i in range(5)],
        objective=dict(
            sense="max", linear=[0, 2, 1, 0, 3], quadratic=[[0, 3, -2], [2, 3, 1]]
        ),
        constraints=[
            dict(id="secret", a=[1, 0, 1, 0, 0], op="ge", rhs=1),
            dict(id="secret", a=[1, 1, 0, 0, 0], op="le", rhs=1),
        ],
        logic=[],
    )


class Checks(unittest.TestCase):
    def test_no_identity(self):
        m = tiny()
        a = st.numerical(m, [2, 0, 4, 1, 3], np.random.default_rng(7))
        self.assertNotIn("secret", json.dumps(a))
        self.assertEqual(set(a._fields), {"sense", "linear", "quadratic", "rows"})
        m["variables"][0]["name"] = "none"
        m["constraints"][0]["id"] = "none"
        self.assertEqual(a, st.numerical(m, [2, 0, 4, 1, 3], np.random.default_rng(7)))

    def test_orders(self):
        m = tiny()
        for i in range(5):
            r = np.random.default_rng(i)
            p = r.permutation(5)
            a = st.numerical(m, p, r)
            y = st.restore(m, a, p, list(product((0, 1), repeat=5)))
            self.assertEqual(sorted(y), list(range(32)))

    def test_same_solution(self):
        m = tiny()
        a = st.numerical(m, list(range(5)), np.random.default_rng(1))
        (x, y, z), dense = kernel.solve(a, 29)
        self.assertFalse(dense)
        self.assertEqual(kernel.solve(a, 29, False), ((x,), False))
        self.assertTrue(all(len(b) == 5 for b in (x, y, z)))

    def test_dense(self):
        a = kernel.Program("min", (1, 0, 1, 0, 9), (), (((1, 2, 3, 4, 5), "ge", 2),))
        (x, y, z), dense = kernel.solve(a, 2)
        self.assertTrue(dense)
        self.assertEqual(x, y)
        self.assertEqual(x, z)

    def test_reject_nonbinary(self):
        m = tiny()
        m["variables"][2]["upper"] = 2
        with self.assertRaisesRegex(ValueError, "binary"):
            st.numerical(m, list(range(5)), np.random.default_rng(9))
