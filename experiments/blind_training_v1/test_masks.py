from collections import Counter
from .data import RUNS, schedule, weights


def test_order_and_mask():
    for s in RUNS:
        assert len(schedule("sft", s)) == 270
        assert len(schedule("bridge", s)) == 180
        g = schedule("guided", s)
        assert len(g) == 450 and g == schedule("equal", s) == schedule("shuffle", s)
        assert Counter(g) == Counter(list(range(90)) + list(range(360)))
        r = dict(id="test", ids=list(range(100)), up=[3, 4, 10, 99])
        a = weights(r, "guided", s)
        b = weights(r, "shuffle", s)
        assert b == weights(r, "shuffle", s) and a != b
        assert Counter(a) == Counter(b) == {1.0: 97, 2.0: 4}
        assert a[-1] == b[-1] == 1.0
        assert (
            weights(r, "equal", s)
            == weights(r, "sft", s)
            == weights(r, "bridge", s)
            == [1.0] * 101
        )
    assert len({tuple(schedule("sft", s)) for s in RUNS}) == 3


def test_question_level_aggregation():
    import pytest
    from .data import ARMS
    from .analyze import contrast

    vals = {}
    for i, s in enumerate(RUNS):
        for a in ARMS:
            good = [int(a == "guided" and j <= i) for j in range(3)]
            vals[s, a] = [
                dict(
                    id=str(k),
                    dataset="novel",
                    hits=dict(full=good, raw=[0] * 3, local=good),
                )
                for k in range(432)
            ]
    res = contrast(vals, "novel")
    assert res["sft"]["attempts"] == 3888
    assert res["sft"]["left"] == 2592
    assert res["sft"]["delta"] == pytest.approx(2 / 3)
    assert res["sft"]["delta_by_seed"] == pytest.approx([1 / 3, 2 / 3, 1])
    assert res["equal"]["holm"] == pytest.approx(5 / 5001)
    assert res["local"]["holm"] == 1
    vals[29, "shuffle"].pop()
    with pytest.raises(ValueError):
        contrast(vals, "novel")
