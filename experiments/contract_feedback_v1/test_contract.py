"""Tiny exhaustive tests for the projection and accounting invariants."""

from itertools import product
from copy import deepcopy
import numpy as np
from qihc.generic.bounded import validate, objective
from .projection import project, symmetric, incidence, distance, witness
from .moves import neighbors, finish


def model(n=8):
    return validate(
        dict(
            schema="bounded-integer-v2",
            variables=[dict(name=f"x{i}", lower=0, upper=1) for i in range(n)],
            objective=dict(sense="max", linear=[1] * n, quadratic=[]),
            constraints=[],
            logic=[],
        )
    )


def test_symmetry():
    m = model()
    x = np.asarray(list(product((0, 1), repeat=8)))
    for weights in ((-2, -4), (-3, 2)):
        m["objective"]["quadratic"] = [[0, 2, weights[0]], [1, 3, weights[1]]]
        initial = deepcopy(m)
        y, kind = project("Task for side labels.", m)
        assert kind == "sym" and symmetric(y) == y and m == initial
        assert np.all(objective(y, x) == objective(y, 1 - x))
        z = objective(m, x) + objective(m, 1 - x)
        assert np.allclose(
            objective(y, x), (z - z[0]) / (2 if weights[0] % 2 == 0 else 1)
        )
        assert project("Select vertices", m)[0] == m


def test_distance():
    a = np.array([[1, 1, 0], [0, 1, 1]])
    assert distance(a, a[::-1]) == 0
    assert distance(a, a[:1]) == 2
    assert distance(a, 1 - a) == 2


def test_incidence():
    m = model(4)
    pairs = [(0, 1), (1, 2), (2, 3)]
    m["constraints"] = [
        dict(id=str(i), a=r, op="ge", rhs=1)
        for i, r in enumerate([[1, 1, 0, 0], [0, 1, 1, 0]])
    ]
    p, k = incidence(m, pairs)
    assert k == "pair" and len(p["constraints"]) == 3
    assert incidence(p, pairs)[0] == p
    assert witness([0, 1, 0, 0], m, p, k)
    m["constraints"][0]["rhs"] = 3
    assert incidence(m, pairs) == (m, "none")


def test_memory():
    for n in (8, 14, 30):
        for op in range(4):
            seen = set()
            rng = np.random.default_rng(17)
            for _ in range(6):
                a, k = neighbors(0, n, op, seen, rng)
                assert len(a) == len(set(a)) == 32 and a[0] == 0 and max(a) < 2**n
            assert len(seen) == 187


def test_fixed_point():
    m = model(10)
    for j in range(4):
        a, _ = finish(m, [1] * 10, "a", 17, j, True)
        assert a == [1] * 10
