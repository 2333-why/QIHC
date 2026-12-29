from .syntax import fix


def test_tuples():
    names = ["x0", "x1"]
    x = '{"variables": [ {"x0":0,1}, {"x1": -4, 3} ],"objective":{"x0":0,1}}'
    assert (
        fix(x, names)
        == '{"variables": [["x0",0,1],["x1",-4,3]],"objective":{"x0":0,1}}'
    )
    assert fix(x, names[::-1]) is None
    assert fix(x + x, names) is None
    assert fix(x.replace("-4", "03"), names) is None
    assert fix(x.replace("x1", "x0"), names) is None
    assert fix(x.replace('"x1": -4, 3', '"x1": 1'), names) is None
    assert fix(x.split("]")[0], names) is None
