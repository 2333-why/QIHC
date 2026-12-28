import numpy as np
from experiments.contract_feedback_v1.test_contract import model
from experiments.conditional_search_v1.block import factors, conditional
from experiments.contract_feedback_v1.moves import finish
from experiments.local_probes_v1 import control
from .policy import after, matched, run_policy


def test_edgeless_matches_blind():
    m = model()
    f = factors(m)
    for j in range(4):
        args = (m, f, [0] * 8, "q", 17, j)
        assert matched(*args) == conditional(*args)[0] == [1] * 8


def test_dense_guard():
    m = model(10)
    m["constraints"] = [dict(id="dense", a=[1] * 10, op="le", rhs=3)]
    p = control.trial(m, [1] * 10, "q", 17)
    z = after(m, factors(m), "q", 17, [1] * 10, True)
    assert z["memory"] == z["program"] == z["random_mask"]
    assert z["memory"] == finish(m, p["start"], "q", 17, p["rule"], True)[0]


def test_missing():
    assert set(run_policy(None, "c", 17, True).values()) == {None}
