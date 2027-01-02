"""Small exhaustive checks on arbitrary anonymous coefficients."""

import itertools as it
import unittest
import numpy as np
from experiments.anonymous_program_v1.kernel import Program
from . import kernel as k


class ResidualTest(unittest.TestCase):
    def setUp(self):
        # Three independent bits touching rows with several operators,
        # one unrelated bit and two boundary coordinates.
        self.p = Program(
            "max",
            (2, -2, 0, 3, -1, 1),
            ((0, 5, 5), (2, 4, -4), (5, 3, 7)),
            (
                ((2, 0, 0, 0, -1, 0), "eq", 1),
                ((0, -3, 0, 0, 0, 2), "ge", 0),
                ((0, 0, -4, 0, 6, 1), "le", 3),
                ((-4, 0, 0, 0, 2, 2), "ge", 0),
            ),
        )
        self.m = k.spec(self.p)
        self.f = k.factors(self.m)
        self.x = np.array(list(it.product(range(2), repeat=6)))
        self.scale = k.objective_scale(self.m)

    def test_coordinate_and_random(self):
        for mask in ([0, 1, 2, 3], [1, 0], [3], [2, 3], [3, 0, 2]):
            args = (self.m, self.f, self.x, np.asarray(mask), self.scale)
            exact = k.corners(*args)
            one, probes, _ = k.probes(*args)
            np.testing.assert_equal(len(probes), max(2, len(set(mask) - {3}) + 1))
            samples = []
            for z in it.product((-1, 1), repeat=len(mask)):
                signs = np.tile(z, (len(self.x), 1))
                values, p, _ = k.probes(*args, signs)
                self.assertEqual(len(p), 2)
                samples.append(values)
            for j in range(3):
                np.testing.assert_array_equal(one[j], exact[j])
                np.testing.assert_allclose(
                    np.mean(samples, axis=0)[j], exact[j], atol=1e-12
                )

    def test_choices(self):
        out, measures, status = k.search(self.p, 25)
        self.assertEqual(len(out), 3)
        self.assertEqual(status, "coupled")
        self.assertGreater(measures[2], 112)
        self.assertLess(measures[0], 37)
        self.assertEqual(k.search(self.p, 25), (out, measures, status))

    def test_structural_zeros(self):
        for rows, tag in [
            ((), "free"),
            ((self.p.rows[0],), "single"),
            ((((1,) * 6, "le", 3),), "dense"),
        ]:
            q = self.p._replace(rows=rows)
            out, info, mode = k.search(q, 12)
            self.assertEqual(mode, tag)
            self.assertEqual(info[2], 112)
            self.assertEqual(out, [out[0]] * 3)

    def test_exact_steps_and_leftover(self):
        for d in (3, 4, 5, 6, 10, 16, 26):
            m = k.spec(
                Program(
                    "min",
                    (2,) * d,
                    (),
                    tuple((tuple(a), "ge", 1) for a in np.eye(d, dtype=int).tolist()),
                )
            )
            f = k.factors(m)
            a, x, work = k.trajectory(m, f, 12, "rows")
            self.assertEqual(work, (37, 0, 1 + 37 * (d + 2), 37))
            _, _, (blocks, last, total, _) = k.trajectory(m, f, 12, "unit")
            self.assertEqual(total, 112)
            self.assertEqual(last, 111 % (d + 2) if 111 % (d + 2) < 3 else 0)
            self.assertEqual(blocks, 111 // (d + 2) + int(111 % (d + 2) >= 3))

    def test_matching_signs(self):
        order = np.array([0, 1])
        with self.assertRaisesRegex(ValueError, "directions"):
            k.probes(self.m, self.f, self.x, order, self.scale, np.zeros((64, 2)))


if __name__ == "__main__":
    unittest.main()
