import numpy as np
from experiments.contract_feedback_v1.test_contract import model
from experiments.conditional_search_v1.block import complete
from .policy import diverse, variant, factors, conditional, independent, linear


def test_parentwise_completion():
    r = np.random.default_rng(9)
    m = model(12)
    m["objective"]["quadratic"] = [[i, i + 1, 2] for i in range(11)]
    m["constraints"] = [dict(id="e", a=[1] * 3 + [0] * 9, op="ge", rhs=1)]
    fac = factors(m)
    for _ in range(15):
        p = r.integers(2, size=(10, 12))
        masks = np.zeros_like(p, dtype=bool)
        expect = []
        for row, x in zip(masks, p, strict=True):
            free = independent(fac[1], r.permutation(12))
            row[free] = True
            expect.append(complete(m, fac, x[None, :], free)[0])
        np.testing.assert_array_equal(diverse(m, fac, p, masks), expect)
    for j in range(4):
        args = (p[j].tolist(), "demo", 17, j)
        assert (
            variant(m, fac, linear(m), *args, np.arange(12))
            == conditional(m, fac, *args)[0]
        )
