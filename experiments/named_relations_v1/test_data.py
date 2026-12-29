import pytest
from .data import shape
from .common import relation


def question(names, edges):
    return (
        "intro\n\nheading\n\n- Users: "
        + names
        + ".\n- Named pairs: "
        + edges
        + ".\noutput format"
    )


def test_period_in_name():
    q = question("Alice, Bob Jr., Tess", "Alice and Tess, Tess and Bob Jr.")
    assert relation(q) == (3, {(0, 2), (1, 2)}, {(0, 1)})
    assert len(shape(q).edges) == 2


def test_invalid_name_pairs():
    for q in (
        question("A, A", "A and A"),
        question("A, B", "B and C"),
        question("A, B", "A and B, B and A"),
    ):
        with pytest.raises(ValueError):
            relation(q)
