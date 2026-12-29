"""Local tests use toy programs only, without inspecting model results on the new cases."""

import json
import numpy as np
from experiments.contract_feedback_v1.test_contract import model
from qihc.generic.bounded import validate, objective, violations
from .infer import parse
from .preflight import prompt
from .cohort import graph_model, wrap


def test_prompt_and_compilation():
    c = wrap("MAXCUT", 8, {"pairs": [[0, 1], [0, 3]]}, "novel", 0, "foo", 123)
    p = prompt(c)
    assert "foo" not in p and "MAXCUT" not in p and "123" not in p
    assert p == prompt(dict(c, gold="fake", optimum=888888))
    doc = {"model": model(8)}
    raw = json.dumps(doc)
    assert parse(c, raw)["model"] == doc["model"]
    assert parse(c, raw[:20])["model"] is None
    assert parse(c, "not a valid document")["model"] is None
    assert parse(c, "```json\n" + raw + "\n```")["model"] == doc["model"]


def test_external_graph_objectives():
    edges = [[0, 1], [0, 2], [1, 2], [2, 3]]
    xs = np.array([[(k >> j) & 1 for j in range(8)] for k in range(256)])
    for task in ("MIS", "MDS", "MVC", "MAXCUT"):
        m = validate(graph_model(task, 8, {"pairs": edges}))
        good = violations(m, xs).sum(1) == 0
        if task == "MAXCUT":
            v = sum((xs[:, i] != xs[:, j]).astype(int) for i, j in edges)
            assert np.all(good) and np.array_equal(objective(m, xs), v)
        else:
            if task == "MIS":
                ok = [all(x[i] + x[j] <= 1 for i, j in edges) for x in xs]
            if task == "MVC":
                ok = [all(x[i] + x[j] >= 1 for i, j in edges) for x in xs]
            if task == "MDS":
                ok = [
                    all(
                        x[i] or any(x[j] for pair in edges if i in pair for j in pair)
                        for i in range(8)
                    )
                    for x in xs
                ]
            assert np.array_equal(good, ok)
            assert np.array_equal(objective(m, xs), xs.sum(1))
