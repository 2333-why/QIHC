"""Check replay identity, no-parse semantics and multiple-comparison denominators."""

from copy import deepcopy
import numpy as np
import pytest
from .common import SEEDS
from .cohort import wrap, graph_model
from .replay import choose, sealed, block
from .report import score_one, family, TRANSFER, PRIMARY
from experiments.full_policy_v1.run import policy
from experiments.conditional_archive_v1.readout import finish


def record(m, c, d):
    return score_one(
        c,
        dict(
            case_id=c["id"],
            value=dict(model=m),
            prompt_tokens=8,
            completion_tokens=13,
            seconds_per_case=0.1,
            device="toy",
        ),
        dict(case=c["id"], **d),
        dict(
            gold=graph_model("MAXCUT", 8, {"pairs": [[0, 1], [1, 2], [2, 3]]}),
            optimum=3,
        ),
    )


def test_parity():
    p = {"pairs": [[0, 1], [1, 2], [2, 3]]}
    c = wrap("MAXCUT", 8, p, "novel", 0, "foo", 234)
    y = graph_model("MAXCUT", 8, p)
    m = deepcopy(y)
    m["objective"]["linear"][1] -= 1
    d = choose(c, m)
    r = record(m, c, d)
    assert d["kind"] == "sym" and r["post_match"] and not r["raw_match"]
    assert r["hits"]["highs"] == [1] and d["status"]["highs"] == "optimal"
    for j, s in enumerate(SEEDS):
        x, local, _ = policy(y, "foo", s, False)
        assert d["out"]["full"][j] == finish(y, block(y), "foo", s, False)
        assert d["out"]["metropolis"][j] == finish(y, block(y), "foo", s, True)
        assert d["out"]["sampled"][j] == x and d["out"]["local"][j] == local
        assert d["out"]["raw"][j] == finish(m, block(m), "foo", s, False)
    assert (
        choose(dict(c, gold="unused", family="unknown", dataset=None), m)["out"]
        == d["out"]
    )
    v = record(None, c, choose(c, None))
    assert not v["valid"] and not any(sum(z) for z in v["hits"].values())


def test_family_and_order():
    a = [
        dict(
            id=str(i),
            dataset="novel",
            hits=dict(
                full=[1, 1, 0], local=[1, 1, 0], raw=[0, 0, 0], sampled=[0, 0, 0]
            ),
        )
        for i in range(432)
    ]
    b = [dict(r, hits=dict(full=[0, 0, 0])) for r in a]
    assert len(PRIMARY) == 4 and len(TRANSFER) == 10
    q = family(dict(llama=a), TRANSFER)
    assert len(q) == 10 and sum(z is None for z in q.values()) == 8
    test = q["llama.full-llama.raw"]
    assert np.isclose(test["delta"], 2 / 3) and test["gains"] == 864
    assert np.isclose(test["holm"], 10 / 5001)
    assert q["llama.full-llama.local"]["holm"] == 1
    with pytest.raises(ValueError):
        family(dict(fresh=a, sft=b[::-1]), PRIMARY)


def test_immutable(tmp_path):
    p = tmp_path / "frozen.json"
    assert sealed(p, dict(a=1)) == sealed(p, dict(a=1))
    with pytest.raises(ValueError):
        sealed(p, dict(a=2))
