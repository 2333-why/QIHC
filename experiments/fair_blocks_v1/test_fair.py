import numpy as np
from experiments.cut_readout_v1.data import matrix
from experiments.cut_readout_v1.kernel import masks
from .schedule import age, trim


def test_all_windows():
    rng = np.random.default_rng(2)
    n = 34
    for threshold in [0.0, 0.04, 0.1, 0.3, 0.6, 1.0]:
        i, j = np.where(np.triu(rng.random((n, n)) < threshold, 1))
        a = matrix(n, i, j, np.ones(len(i), int))
        sets = age(a.indptr, a.indices, n, "toy", 101, 77)
        for f in sets:
            assert a[f][:, f].nnz == 0
            assert (a[:, f].sum(axis=1).A.ravel() + np.isin(np.arange(n), f) > 0).all()
        for i, d in enumerate(np.diff(a.indptr)):
            for first in range(len(sets) - d):
                assert any(i in f for f in sets[first : first + d + 1])
        u, v = trim(sets[:37], masks(a, "toy", 101), "toy", 101)
        assert list(map(len, u)) == list(map(len, v))
