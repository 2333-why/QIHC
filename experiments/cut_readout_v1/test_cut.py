"""Independent exhaustive and generic-reference tests on signed toy graphs."""

import numpy as np
from itertools import combinations
from experiments.blind_transfer_v1.cohort import graph_model
from experiments.conditional_archive_v1.readout import prefix
from experiments.conditional_search_v1.block import factors
from .kernel import cuts, draw, masks, serial
from .data import matrix
from .two_color import region, solve, alternate


def toy(k):
    rng = np.random.default_rng(k)
    n = 8
    edges = np.array(list(combinations(range(n), 2)))
    i, j = edges[rng.random(len(edges)) < 0.3].T
    w = rng.choice([-1, 1], size=len(i))
    return matrix(n, i, j, w)


def test_exhaustive_balanced_region():
    xs = np.array([[(i >> p) & 1 for p in range(8)] for i in range(256)])
    up = 0
    for k in range(24):
        a = toy(k)
        values = cuts(a, xs)
        brute = sum(
            int(a[i, j]) * (xs[:, i] != xs[:, j]) for i, j in combinations(range(8), 2)
        )
        assert np.array_equal(values, brute)
        f = masks(a, "toy", k)[0]
        first, second, flip = region(a, f, "toy", k)
        inside = np.r_[first, second]
        rest = np.setdiff1d(np.arange(8), inside)
        for x in xs[k::44]:
            y = solve(a, x, first, second, flip)
            z, _ = alternate(a, x, first, second)
            legal = np.all(xs[:, rest] == x[rest], axis=1)
            best = int(values[legal].max())
            moves = (xs[legal & (values == best)] != x).sum(axis=1)
            assert np.array_equal(x[rest], y[rest])
            assert cuts(a, y) == best >= cuts(a, z) >= cuts(a, x)
            assert (y != x).sum() == moves.min()
            up += int(cuts(a, y) > cuts(a, z))
    assert up > 0


def test_replay_sparse_prefix():
    for s in (101, 211, 307):
        a = toy(s)
        m = graph_model("MAXCUT", 8, {"pairs": []})
        m["objective"]["linear"] = np.array(a.sum(axis=1)).reshape(-1).tolist()
        m["objective"]["quadratic"] = [
            [i, j, -2 * int(a[i, j])] for i, j in combinations(range(8), 2) if a[i, j]
        ]
        fac = factors(m)
        blocks = masks(a, "toy", s)
        for metro in [False, True]:
            best, sampled, _, last = draw(
                a, "toy", s, blocks, "metro" if metro else "heat"
            )
            x, u = prefix(m, fac, "toy", s, metro, True)
            y, v = prefix(m, fac, "toy", s, metro, False)
            assert np.array_equal(x, best[1]) and np.array_equal(y, sampled[1])
            assert np.array_equal(last, u) and np.array_equal(u, v)
            assert best[0] >= sampled[0]
        serial(a, "toy", s, 111)
        serial(a, "toy", s, sum(map(len, blocks)), True)


def test_conditional_expectation():
    h = np.array([-3, 1, 0, -2, 2], float)
    for t in [0.1, 0.5, 1.0, 2.0]:
        p = 1 / (1 + np.exp(-h / t))
        x = np.array(
            [[(k >> i) & 1 for i in range(len(h))] for k in range(2 ** len(h))]
        )
        mass = np.prod(np.where(x == 1, p, 1 - p), axis=1)
        advantage = mass @ ((x @ h).max() - x @ h)
        assert np.isclose(advantage, np.sum(abs(h) / (1 + np.exp(abs(h) / t))))


def test_partial_order_uses_global_vertex_ids():
    from .kernel import greedy

    n = 64
    a = matrix(n, np.array([0, 61, 62]), np.array([63, 63, 63]), np.array([1, 1, -1]))
    for order in ([63], [63, 61, 62, 3], [61, 62, 63, 3], []):
        got = greedy(a.indptr, a.indices, np.asarray(order, dtype=np.int64))
        expected = []
        for v in order:
            if all(a[i, v] == 0 for i in expected):
                expected.append(v)
        assert got.tolist() == expected
    first = np.array([0, 61, 62])
    _, second, flip = region(a, first, "toy", 17)
    assert 63 not in second and len(second) == 60 and not flip.any()
