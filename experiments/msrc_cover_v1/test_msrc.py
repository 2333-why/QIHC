from .kernel import blocks, draw, serial, min_degree
from .data import adjacency
from .run import validate_against_general


def test_specialization():
    for n in (11, 20):
        c = dict(
            id="chain",
            n=n,
            edges=[(i, i + 1) for i in range(n - 1)] + [(0, 3), (4, 6), (0, 4)],
        )
        a = adjacency(c)
        x = min_degree(a)
        assert all(x[i] or x[j] for i, j in c["edges"])
        for s in (401, 421):
            masks = blocks(a, c["id"], s)
            row = {}
            for key in ("gibbs", "greedy", "coin", "metro", "degree"):
                row[key], sample = draw(a, c["id"], s, masks, key)
                if key == "gibbs":
                    row["sampled"] = sample
            row["single"] = serial(a, c["id"], s, 111)
            validate_against_general(c, s, row)
