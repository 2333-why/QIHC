from copy import deepcopy
from experiments.blind_transfer_v1.cohort import graph_model
from experiments.contract_feedback_v1.report import canonical
from .vote import project
from .test_data import question
from .common import relation
from .replay import choose
from .analyze import mark

Q = question(
    "A, B, C, D, E, F, G, H, I, J",
    "A and B, B and C, C and D, D and E, F and G, G and H, I and J",
)


def make(pairs, task="MIS"):
    return graph_model(task, 10, dict(pairs=sorted(pairs)))


def test_deletion_and_votes():
    n, e, other = relation(Q)
    for truth, side, label in [(e, other, "pairs"), (other, e, "inverse")]:
        exact = make(truth)
        assert project(Q, exact)[0] == exact
        m = make(sorted(truth)[:3])
        p, a, k, proof = project(Q, m)
        assert (
            k == label and canonical(p) == canonical(exact) and proof["distinct"] == 3
        )
        assert a == m
        mix = make(sorted(truth)[:2] + sorted(side)[:1])
        assert canonical(project(Q, mix)[0]) == canonical(exact)
        wrong = make(sorted(truth)[:2] + sorted(side)[:2])
        assert project(Q, wrong)[0] == wrong


def test_duplicate_rows_and_preservation():
    n, e, _ = relation(Q)
    m = make(sorted(e)[:2])
    m["constraints"] *= 3
    assert project(Q, m)[0] == m
    draft = make(sorted(e)[:3], "MVC")
    orig = deepcopy(draft)
    p, _, _, _ = project(Q, draft)
    assert p["objective"] == draft["objective"] and orig == draft
    assert all(r["op"] == "ge" and r["rhs"] == 1 for r in p["constraints"])
    draft["constraints"][0]["rhs"] = 0
    assert project(Q, draft)[0] == draft


def test_end_to_end_without_external_labels():
    n, e, _ = relation(Q)
    c = dict(
        id="test",
        family="MIS",
        variable_names=["x" + str(i) for i in range(n)],
        question=Q,
    )
    for m in (None, make(e), make(sorted(e)[:3])):
        r = dict(
            value=dict(model=m),
            completion_tokens=1,
            prompt_tokens=4,
            seconds_per_case=0,
        )
        z = choose("test", Q, m)
        out = mark(c, r, z, dict(gold=make(e), optimum=6))
        if m:
            assert out["post_match"]
            assert out["hits"]["highs"] == [1]
        else:
            assert not out["valid"] and sum(out["hits"]["full"]) == 0
