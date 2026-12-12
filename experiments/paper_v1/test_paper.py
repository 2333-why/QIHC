import json
import numpy as np
from qihc.generic.bounded import VERSION
from .common import ARMS, DS, SOURCES
from .gpu import order
from .checks import graph
from .sampling import labels
from .feedback import edit_message
from .score import paired


def fixture():
    m = dict(
        schema=VERSION,
        variables=[dict(name="x", lower=0, upper=3)],
        objective=dict(sense="max", linear=[1], quadratic=[]),
        constraints=[dict(id="limit", a=[1], op="le", rhs=1)],
        logic=[],
    )
    c = dict(
        id="test",
        dataset="nlco",
        variable_names=["x"],
        question="Maximize x subject to x <= 1",
    )
    return c, m


def test_graph():
    c, m = fixture()
    weights = dict.fromkeys(
        [
            "feedback",
            "sft",
            "solver_rl",
            "sdpo",
            "pvcd",
            *DS,
            *["editor_" + d for d in DS],
            *["judge_" + d for d in DS],
        ],
        "fixture",
    )
    graph(
        dict(weights=weights),
        [c, dict(c, dataset="dcp", id="b")],
        [dict(model=m), dict(model=None, error="invalid", raw="")],
    )
    assert [len(a) for a in ARMS.values()] == [12, 13, 24]


def test_sources():
    c, m = fixture()
    for a in [*SOURCES, "empty", "assignment", "shuffle", "residual"]:
        msg = edit_message(c, m, a)
        obs = json.loads(msg.rsplit("\n", 1)[1])["observations"]
        assert len(obs) == (0 if a == "empty" else 12)
        if a == "assignment":
            assert all(set(o) == {"x"} for o in obs)
    assert all(not x for x in labels(dict(case=c, candidate=m, gold=m)).values())


def test_controls():
    for s in [17, 29, 43]:
        o = order(3, 6, 2, s, False)
        assert sorted(o) == [0, 0, 1, 1, 2, 2, 3, 4, 5]
        a = order(3, 6, 2, s, True)
        assert a[:6] == o[:6] and len(a) == 9 and max(a) == 2
    r = paired([dict(template="a"), dict(template="a")], np.array([1.0, -1.0]))
    assert r["ci95"] == [0.0, 0.0] and r["p"] == 1
