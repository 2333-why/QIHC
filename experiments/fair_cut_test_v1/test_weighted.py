import numpy as np
from experiments.cut_readout_v1.data import matrix
from experiments.cut_readout_v1.kernel import draw, serial
from .weighted import masks, coloring, run
from .data import parse


def test_units():
    n = 26
    i, j = np.triu_indices(n, 1)
    rng = np.random.default_rng(0)
    use = rng.random(len(i)) < 0.18
    a = matrix(n, i[use], j[use], rng.choice([-1, 1], size=sum(use))).astype(np.int64)
    for s in (101, 211, 307):
        b = masks(a, "toy", s, 37)
        for mode in ("heat", "greedy", "metro"):
            y, x, _, _ = draw(a, "toy", s, b, mode, True)
            z, u = run(a, "toy", s, b, mode)
            assert np.array_equal(z[1], y[1]) and np.array_equal(u[1], x[1])
            assert y[0] == z[0] and x[0] == u[0]
        single, _ = run(a, "toy", s, b, "single")
        ref = serial(a, "toy", s, sum(map(len, b)), True)
        assert np.array_equal(single[1], ref[1])
    for c in coloring(a, "toy", 101, 400):
        assert not a[c][:, c].nnz


def test_rescaling():
    a = parse(b"60 5\n1 3 400000\n3 4 -53000\n7 8 0\n5 4 2\n7 9 -1\n")
    assert a.nnz == 8
    b = masks(a, "toy", 307, 400)
    for mode in ("heat", "metro", "greedy", "single"):
        y, _ = run(a, "toy", 307, b, mode)
        z, _ = run(11 * a, "toy", 307, b, mode)
        assert y[0] * 11 == z[0] and np.array_equal(y[1], z[1])
