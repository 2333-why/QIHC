from experiments.contract_feedback_v1.test_contract import model
from experiments.conditional_archive_v1.readout import prefix
from .run import factors, alternative, SEEDS


def test_replication():
    for s in SEEDS:
        m = model(12)
        m["objective"]["quadratic"] = [[i, i + 1, 3] for i in range(11)]
        m["constraints"] = [dict(id="c", a=[1, 1, 1] + [0] * 9, op="le", rhs=1)]
        f = factors(m)
        assert alternative(m, f, "q", s, "gibbs") == prefix(m, f, "q", s)[0]
        for h in ("greedy", "coin"):
            assert set(alternative(m, f, "q", s, h)) <= {0, 1}
