import numpy as np
from qihc.generic.bounded import objective, violations
from experiments.contract_feedback_v1.test_contract import model
from experiments.feedback_blocks_v1.kernel import heat, factors
from experiments.full_policy_v1.controls import metropolis
from .readout import prefix


def test_same_chain_and_dominance():
    for s in [17, 29, 43]:
        m = model(12)
        m["objective"]["quadratic"] = [[i, i + 1, -2] for i in range(11)]
        m["constraints"] = [dict(id="b", a=[1] * 3 + [0] * 9, op="le", rhs=1)]
        f = factors(m)

        def rank(x):
            return violations(m, x).sum(), -objective(m, x)

        for metro in (False, True):
            orig, a = prefix(m, f, "c", s, metro, False)
            new, b = prefix(m, f, "c", s, metro, True)
            assert np.array_equal(a, b)
            assert rank(new) <= rank(orig)
            assert orig == (
                metropolis(m, f, "c", s, True)
                if metro
                else heat(m, f, "c", s, True, True)
            )
