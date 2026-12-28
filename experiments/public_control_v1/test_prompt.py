from .prompt import relations, adapt
from experiments.contract_feedback_v1.test_contract import model


def test_ambiguous():
    assert not relations("A,B\nB,C\nA,B", list("ABC"))
    assert not relations("2,3\n4,1\n1,4", [1, 2, 3, 4])
    assert not relations("A,B\nB,C\nC,D\n\nB,D\nA,D\nA,C", list("ABCD"))


def test_identifier_order():
    edges = [(0, 1), (0, 2), (1, 3)]
    assert relations("D,E\nA,D\nE,F", list("DEAF")) == edges
    assert (
        relations(
            '{"edges":[{"s":"A","t":"D"},{"s":"E","t":"D"},{"s":"F","t":"E"}]}',
            list("DEAF"),
        )
        == edges
    )


def test_partition_contract():
    m = model()
    m["objective"]["quadratic"] = [[0, 1, -2]]
    assert adapt("binary x", m) == (m, "none")
    y, k = adapt(
        "task\nEvaluation output convention: x0,...,x7 denote partition membership (0/1)",
        m,
    )
    assert k == "sym" and y["objective"]["linear"] == [1, 1, 0, 0, 0, 0, 0, 0]
