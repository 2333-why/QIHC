from itertools import product
import numpy as np
from experiments.blind_transfer_v1.cohort import graph_model
from .probe import forced, scoring, probe, ARMS, K
from qihc.generic.bounded import violations


def test_forcing_is_exact_for_individual_bits():
    x = np.asarray(list(product((0, 1), repeat=3)))
    for a in product((-1, 0, 2), repeat=3):
        for op in ("le", "eq", "ge"):
            for rhs in range(-3, 6):
                row = dict(a=a, op=op, rhs=rhs)
                mask = forced(row)
                y = x @ a
                v = {"le": y > rhs, "eq": y != rhs, "ge": y < rhs}[op]
                if not v.any():
                    assert np.all(mask == -1)
                else:
                    z = x[v]
                    assert np.array_equal(
                        mask, np.where(np.ptp(z, axis=0) == 0, z[0], -1)
                    )


def test_transformed_energy():
    m = graph_model("MIS", 6, dict(pairs=[[2, 3]]))
    g = graph_model("MIS", 6, dict(pairs=[[0, 1], [2, 3], [4, 5]]))
    x = np.asarray(list(product((0, 1), repeat=6)))
    for k in (0, 1):
        e, _, _ = scoring(m, g, [0, 2], x, np.full(len(x), k))
        v = violations(g, x) > 0
        assert np.array_equal(e == 0, v[:, [1, 3][k]] & (v.sum(1) == 1))
    for a in ARMS:
        r = probe(m, g, "test", 101, a)
        assert r["states"] == 1536 and len(r["cards"]) == 2
        assert r["clamped"] == (K * 2 if a.startswith("direct") else 0)
