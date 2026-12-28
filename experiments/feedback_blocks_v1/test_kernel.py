import numpy as np
from itertools import product
from qihc.generic.factor_search import energy
from experiments.conditional_search_v1.block import factors
from experiments.contract_feedback_v1.test_contract import model
from .kernel import differences


def test_exact_all_corners():
    m = model(8)
    m["objective"]["quadratic"] = [[0, 2, 4], [1, 7, -3], [4, 6, 2]]
    m["constraints"] = [
        dict(id="z", a=[1, 0, 1, 1, 0, 0, 0, 0], rhs=1, op="le"),
        dict(id="u", a=[0, 1, 0, 0, 0, 0, 1, 0], rhs=0, op="eq"),
    ]
    f = factors(m)
    g = np.array([0, 1, 4, 5])
    x = np.array(list(product((0, 1), repeat=8)))
    delta = differences(m, f, x, g)
    x[:, g] = 0
    e0 = energy(m, x, np.array([3.0, 3.0]))
    for b in product((0, 1), repeat=len(g)):
        x[:, g] = b
        assert np.allclose(e0 + delta @ b, energy(m, x, np.array([3.0, 3.0])))
