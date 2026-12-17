"""Exercise all branches in a temporary directory on one real draft per dataset."""

import tempfile
from pathlib import Path
from unittest.mock import patch
from . import score, study
from .study import save, load, file, verify, infer


def smoke():
    m, rows = verify()
    subset = [
        next(r for r in rows if r["valid"] and r["case"]["dataset"] == ds)
        for ds in ("nlco", "dcp")
    ]
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(study, "OUT", Path(tmp)),
        patch.object(score, "OUT", Path(tmp)),
    ):
        for row in subset:
            c = row["case"]
            r = infer(row, lambda _: "{}", lambda _, k: list(range(k)))
            save(file("predictions", c), dict(r, calls=[], elapsed=0))
            score.score(row)
            score.score(row)
            records = load(file("scores", c))["scores"]
            assert records["true"] == records["compile"] == records["text"]
            assert records["text/llm"] == records["true/llm"]
            assert all(len(v) == 3 for v in records.values())
        score.report(subset, m)
        print("SMOKE PASSED")


if __name__ == "__main__":
    smoke()
