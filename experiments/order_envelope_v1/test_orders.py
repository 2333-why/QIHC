from itertools import permutations, product
import numpy as np
from experiments.blind_transfer_v1.cohort import graph_model
from experiments.conditional_archive_v1.readout import prefix
from experiments.conditional_search_v1.block import factors
from .envelope import choose, envelope


def test_prefix_extremum_and_probability():
    pref = np.array([0.1, 0.4, 0.6, 0.7])
    dv = np.array([0, 1, -1, 0])
    dc = np.array([-2, -3, 2, 0])

    def key(z):
        return (int(z @ dv), int(z @ dc))

    xs = [np.array(z) for z in product([0, 1], repeat=4)]
    for old in xs:
        prob = 0.0
        for new in xs:
            order, best, strict, risk = choose(
                old[None, :], new[None, :], dv[None, :], dc[None, :], pref[None, :]
            )
            winners = []
            for perm in permutations(range(4)):
                cur = old.copy()
                winners.append(key(cur))
                for i in perm:
                    cur[i] = new[i]
                    winners.append(key(cur))
            assert key(order[0]) == min(winners)
            assert key(best[0]) == min(map(key, xs))
            assert bool(strict[0]) == (key(best[0]) < key(order[0]))
            prob += strict[0] * np.where(new, pref, 1 - pref).prod()
        assert np.isclose(prob, risk[0])


def test_history_parity():
    for kind in ("MDS", "MAXCUT", "MIS", "MVC"):
        m = graph_model(kind, 9, dict(pairs=[[0, 1], [0, 4], [1, 4], [1, 6], [4, 8]]))
        z = envelope("test", 17, m=m)
        assert z["pre"]["conditional"] == prefix(m, factors(m), "test", 17)[0]
        assert z["pre"]["sampled"] == prefix(m, factors(m), "test", 17, False, False)[0]
