from itertools import product
import numpy as np
from .merge import combine, is_cover, policy
from experiments.msrc_cover_v1.kernel import draw, blocks


def test_all_parent_pairs_and_completions():
    rng = np.random.default_rng(26)
    for n in (4, 5, 6):
        for _ in range(6):
            g = np.triu((rng.random((n, n)) < 0.4).astype(int), 1)
            a = g + g.T
            xs = [x for x in product([0, 1], repeat=n) if is_cover(a, x)]
            for x, y in product(xs, repeat=2):
                out = combine(a, x, y)
                agree = [i for i in range(n) if x[i] == y[i]]
                assert is_cover(a, out) and all(out[i] == x[i] for i in agree)
                assert sum(out) == min(
                    sum(z) for z in xs if all(z[i] == x[i] for i in agree)
                )


def test_reproduce_archive():
    a = np.eye(12, k=1, dtype=int) + np.eye(12, k=-1, dtype=int)
    s = 401
    x = draw(a, "demo", s, blocks(a, "demo", s), "gibbs")[0]
    res, _ = policy(a, "demo", s, x)
    assert sum(res["merged"]) <= sum(res["select"])


def test_certificate_identity_and_ordinal_check(monkeypatch):
    import pytest
    from . import score
    from experiments.msrc_cover_v1.data import SHA
    from experiments.msrc_cover_v1.score import valid

    c = dict(id="one_edge", n=2, edges=[(0, 1)])
    ref = dict(id=c["id"], source=SHA, status=0, objective=1, bound=1.0)
    for x in [[0, 1], [1, 0]]:
        valid(c, dict(ref, x=x))
    with pytest.raises(ValueError):
        valid(c, dict(ref, x=[0, 0]))
    with pytest.raises(ValueError):
        valid(c, dict(ref, x=[1, 0], bound=0.5))
    rows = [("one_edge", 1), ("two_components", 2)]
    monkeypatch.setattr(score, "OBJECTIVES", score.value_digest(rows))
    score.check_objectives(rows)
    with pytest.raises(ValueError):
        score.check_objectives(rows[::-1])
    with pytest.raises(ValueError):
        score.check_objectives([rows[0], ("two_components", 1)])
