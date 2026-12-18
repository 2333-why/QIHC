"""End-to-end dry run with real frozen data, simulated token scores and isolated files."""

from pathlib import Path
import tempfile
from unittest.mock import patch
from . import study, score
from .study import save, load, digest, path, PLAN, verify, predict


def smoke():
    m, rows = verify()
    sub = []
    for ds in ("nlco", "dcp"):
        group = [r for r in rows if r["case"]["dataset"] == ds]
        for pred in (
            lambda r: r["questions"],
            lambda r: r["a"] is None,
            lambda r: r["a"] and not r["questions"],
        ):
            choice = next((r for r in group if pred(r)), None)
            if choice:
                sub.append(choice)
    with (
        tempfile.TemporaryDirectory() as d,
        patch.object(study, "OUT", Path(d)),
        patch.object(score, "OUT", Path(d)),
    ):
        for row in sub:
            c = row["case"]
            res = predict(row, lambda t, n: [0.0] * n)
            save(
                path("predictions", c),
                dict(res, calls=[], seconds=0, manifest=digest(PLAN)),
            )
            score.score(row)
            score.score(row)
            r = load(path("scores", c))["scores"]
            assert r["base"] == r["text"] == r["witness"] == r["swapped"]
            assert r["rule"] == r["llm"]
            assert all(len(v) == 3 for v in r.values())
        score.report(sub, m)
        print("SMOKE PASSED", len(sub))


if __name__ == "__main__":
    smoke()
