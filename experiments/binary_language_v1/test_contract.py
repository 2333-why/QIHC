import numpy as np
from qihc.generic.bounded import objective, violations
from .notation import parse, compile_model, prompt


def test_roundtrip():
    names = ["x0", "x1", "x2"]
    y = '{"sense":"min","linear":[4,0,-3],"quadratic":[[0,2,2]],"rows":[["ge",1,[0,2]]],"dense":[["le",7,[3,5,1]]]}'
    m = compile_model(y, names)
    assert objective(m, np.array([1, 0, 1])) == 3
    assert violations(m, np.array([0, 1, 0])).tolist() == [0, 1, 0]
    assert violations(m, np.ones(3)).tolist() == [0, 0, 2]
    c = dict(variable_names=names, question="test")
    assert parse(c, y)["model"] == m
    assert parse(dict(**c, family="unavailable"), y)["model"] == m
    assert prompt(c) == prompt(dict(**c, family="forbidden", reference="never"))


def test_schema():
    c = dict(variable_names=["x0", "x1"])
    s = '{"sense":"max","linear":1'
    assert parse(c, s + "}")["model"]["objective"]["linear"] == [1, 1]
    for extra in [
        ',"rows":[["le",1,[0,0]]]',
        ',"rows":[["le",1,[-1]]]',
        ',"args":[]',
        ',"linear":1',
        ',"quadratic":[[0,1,2],[0,1,4]]',
        ',"dense":[["le",1,[3]]]',
    ]:
        assert parse(c, s + extra + "}")["model"] is None
