import numpy as np

from experiments.contract_feedback_v1.test_contract import model
from experiments.conditional_archive_v1.readout import prefix
from experiments.full_policy_v1.run import policy
from .run import eligible, one_seed, sample_only, run_arm


def test_timing_control_reproduces_untimed_arithmetic():
    m = model(12)
    m["objective"]["quadratic"] = [[i, i + 1, -2] for i in range(11)]
    m["constraints"] = [dict(id="b", a=[1] * 3 + [0] * 9, op="le", rhs=1)]
    fac = eligible(m)
    assert fac is not None
    for s in (17, 29, 43):
        x, states = prefix(m, fac, "c", s, read=False)
        y, other = sample_only(m, fac, "c", s, 37)
        assert x == y and np.array_equal(states, other)
        sampled, local, _ = policy(m, "c", s, False)
        old = dict(
            sampled=[sampled],
            fresh_post_local=[local],
            fresh_post=[run_arm("conditional", m, fac, "c", s)[1]["final"]],
        )
        result = one_seed({"id": "c"}, m, fac, s, old, 0)
        assert all(0 < t["prefix_ns"] < t["total_ns"] for t in result["arms"].values())
    m["constraints"][0]["a"] = [1] * 12
    assert eligible(m) is None
    assert eligible(None) is None


def test_timing_and_paired_score_units():
    from .score import summarize

    m = model(8)
    trials = []
    for _ in range(3):
        arms = {}
        for k, i in zip(
            ("conditional", "sampled", "longer", "local"), (2, 1, 3, 4), strict=True
        ):
            arms[k] = dict(
                pre=[0] * 8,
                final=[int(k == "conditional")] * 8,
                prefix_ns=i * 1000000,
                total_ns=i * 2000000,
            )
        trials.append(dict(strict=False, arms=arms))
    r = summarize([({"id": "t"}, trials, dict(gold=m, optimum=8))])
    assert r["tied"] == 3
    assert r["pre"]["counts"]["conditional"] == [0, 3]
    assert r["final"]["counts"]["conditional"] == [3, 3]
    assert r["final"]["contrasts"]["longer"]["wins"] == 3
    assert r["final"]["timing"]["conditional"]["quartiles_ms"] == [4, 4, 4]
    assert r["final"]["timing"]["conditional"]["paired_median_ratio"] == 2
