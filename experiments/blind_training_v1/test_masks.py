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
