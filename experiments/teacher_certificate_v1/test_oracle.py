from itertools import product
import numpy as np
from experiments.blind_transfer_v1.cohort import graph_model
from .oracle import discordant, oracle, first_hits


def test_disagreement_includes_tie_and_sign():
    for u in product(range(3), repeat=4):
        for v in product(range(3), repeat=4):
            pair = discordant(np.array(u), np.array(v))
            test = lambda i, j: np.sign(u[i] - u[j]) != np.sign(v[i] - v[j])
            assert (pair is not None) == any(
                test(i, j) for i in range(4) for j in range(i)
            )
            if pair is not None:
                assert test(*pair)


def test_witness_and_singleton():
    g = graph_model("MIS", 8, dict(pairs=[[0, 1], [1, 2], [2, 3]]))
    m = graph_model("MIS", 8, dict(pairs=[[2, 3]]))
    m["objective"]["linear"][0] = 3
    rec = oracle(m, g)
    assert rec["total"] == 256 and rec["reachable"] == [-1, 0, 1]
    assert first_hits(m, g, rec["cards"] * 2) == [0, 1, 2]
    z = oracle(g, g)
    assert not z["reachable"] and z["both"] > 0
