from itertools import product
import numpy as np
from qihc.generic.bounded import violations, objective
from experiments.contract_feedback_v1.test_contract import model
from .block import factors, independent, complete, conditional


def test_block_exhaustive():
    rng = np.random.default_rng(17)
    for seed in range(20):
        m = model(8)
        m["objective"] = dict(
            sense="min" if seed % 2 else "max",
            linear=rng.integers(-2, 3, 8).tolist(),
            quadratic=[[0, 1, -2], [2, 2, 1], [2, 3, 3], [3, 4, -3]],
        )
        for i, op in enumerate(("eq", "ge", "le")):
            a = np.zeros(8, int)
            a[rng.choice(8, size=3, replace=False)] = [2, -1, 1]
            m["constraints"].append(dict(id=str(i), a=a.tolist(), op=op, rhs=1))
        f = factors(m)
        free = independent(f[1], rng.permutation(8))
        assert np.all(f[0][:, free].sum(1) <= 1)
        parents = rng.integers(0, 2, (10, 8))
        out = complete(m, f, parents, free)
        for p, y in zip(parents, out):
            states = np.tile(p, (2 ** len(free), 1))
            states[:, free] = list(product((0, 1), repeat=len(free)))

            def keys(z):
                return list(zip(violations(m, z).sum(1), objective(m, z) * f[-1]))

            assert keys(y[None, :])[0] == min(keys(states))
            assert np.array_equal(np.delete(p, free), np.delete(y, free))


def test_full_block():
    m = model(10)
    for op in range(4):
        x, w = conditional(m, factors(m), [0] * 10, "x", 17, op)
        assert w == [10] * 6 and x == [1] * 10
