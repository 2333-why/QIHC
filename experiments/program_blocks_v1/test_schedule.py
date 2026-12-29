import numpy as np
from experiments.blind_transfer_v1.cohort import graph_model
from experiments.order_envelope_v1.envelope import envelope, eligible
from .schedule import schedule, chain, solve


def test_constraint_graph():
    for kind in ("MDS", "MVC", "MIS", "MAXCUT"):
        m = graph_model(
            kind,
            11,
            dict(
                pairs=[[0, 1], [0, 4], [2, 3], [4, 5], [5, 7], [7, 8], [8, 9], [6, 8]]
            ),
        )
        fac = eligible(m)
        bs, stat = schedule(fac[1], "test", 17)
        assert stat["wait"]["unseen"] == 0
        for b in bs.values():
            assert len(b) == 37
            for w in b:
                assert not np.triu(fac[1][np.ix_(w, w)], k=1).any()
        assert [len(z) for z in bs["short_redraw"]] == [
            len(z) for z in bs["short_wait"]
        ]
        assert (
            chain(bs["redraw"], "test", 17, m, fac, None)
            == envelope("test", 17, m=m)["pre"]["conditional"]
        )


def test_msrc_and_fallback():
    adj = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    p = dict(**envelope("cover", 401, adj=adj), eligible=True)
    t = solve("cover", 401, p, adj=adj)
    assert t["pre"]["redraw"] == p["pre"]["conditional"]
    p = dict(pre=dict(conditional=None), final=dict(conditional=None), eligible=False)
    assert solve("bad", 17, p)["final"]["wait"] is None
