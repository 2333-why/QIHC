import numpy as np
from itertools import product
from qihc.generic.bounded import objective, violations
from experiments.contract_feedback_v1.test_contract import model
from .controls import highs


def test_milp_exhaustive():
    states = np.array(list(product((0, 1), repeat=8)))
    for sense in ("min", "max"):
        m = model(8)
        m["objective"]["sense"] = sense
        m["objective"]["quadratic"] = [[0, 1, -2], [2, 2, 4], [3, 4, -8]]
        m["constraints"] = [dict(id="row", a=[1, 1, 1, 1, 1, 1, 1, 1], op="eq", rhs=4)]
        x, status = highs(m)
        assert status == "optimal"
        sign = 1 if sense == "min" else -1
        assert sign * objective(m, x) == np.min(
            sign * objective(m, states[violations(m, states).sum(1) == 0])
        )
