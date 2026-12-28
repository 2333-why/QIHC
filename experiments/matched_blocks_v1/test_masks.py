from itertools import product
import numpy as np
from qihc.generic.bounded import violations, objective
from qihc.generic.factor_search import objective_scale
from experiments.contract_feedback_v1.test_contract import model
from experiments.conditional_archive_v1.readout import corners
from experiments.conditional_search_v1.block import factors, independent
from .masks import linear, jacobi, bijections


def sample():
    m = model(6)
    m["constraints"] = [
        dict(id=str(i), a=a, op=op, rhs=i)
        for i, (a, op) in enumerate(
            [
                ([1, 2, -1, 0, 0, 0], "ge"),
                ([0, 1, 0, 0, 1, 0], "le"),
                ([0, 0, 0, 2, 0, 1], "eq"),
            ]
        )
    ]
    m["objective"]["quadratic"] = [[1, 4, 3], [2, 3, -2], [4, 5, 1], [1, 1, 2]]
    return m


def test_parallel_single_site_responses_are_exact():
    m = sample()
    fac = factors(m)
    scale = objective_scale(m)
    x = np.array(list(product((0, 1), repeat=6)))
    for free in [np.array([0, 1, 2, 3, 5]), np.arange(6), np.array([2])]:
        d, dv, dc = jacobi(linear(m), fac, x, free, scale)
        for j, k in enumerate(free):
            a = x.copy()
            b = x.copy()
            a[:, k] = 0
            b[:, k] = 1
            va, vb = violations(m, a), violations(m, b)
            cost = objective(m, a) - objective(m, b)
            np.testing.assert_array_equal(dc[:, j], cost)
            np.testing.assert_array_equal(dv[:, j], (vb - va).sum(1))
            np.testing.assert_allclose(
                d[:, j], cost / scale + 3 * (vb**2 - va**2).sum(1)
            )


def test_independent_masks_match_both_corners():
    for m in (sample(), model(6)):
        fac = factors(m)
        scale = objective_scale(m)
        x = np.array(list(product((0, 1), repeat=6)))
        for k in range(20):
            free = independent(fac[1], np.random.default_rng(k).permutation(6))
            np.testing.assert_array_equal(
                jacobi(linear(m), fac, x, free, scale), corners(m, fac, x, free, scale)
            )
            maps = bijections(fac[1], "q", k)
            degree = (fac[1] & ~np.eye(6, dtype=bool)).sum(1)
            assert np.array_equal(degree[maps["by_degree"]], degree)
            assert all(len(set(p)) == 6 for p in maps.values())
