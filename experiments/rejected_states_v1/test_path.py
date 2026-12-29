from experiments.blind_transfer_v1.cohort import graph_model
from experiments.target_teacher_v1.probe import probe
from experiments.teacher_certificate_v1.oracle import first_hits
from .paths import trial


def test_exact_path():
    m = graph_model("MIS", 10, dict(pairs=[[2, 3], [0, 4], [1, 6]]))
    g = graph_model("MIS", 10, dict(pairs=[[2, 3], [0, 4], [1, 6], [2, 5], [4, 7]]))
    g["objective"]["linear"][1] = 2
    for s in (101, 211, 307):
        z = trial(m, g, "test", s)
        assert z["all"] == probe(m, g, "test", s, "heat")["cards"]
        assert z["uniform"] == probe(m, g, "test", s, "uniform")["cards"]
        for x in z.values():
            assert len(first_hits(m, g, x)) == len(x)
        assert len(z["last"]) <= len(z["visited"]) <= len(z["all"])


def test_no_change():
    m = graph_model("MVC", 10, dict(pairs=[[2, 3]]))
    assert all(not a for a in trial(m, m, "same", 211).values())
