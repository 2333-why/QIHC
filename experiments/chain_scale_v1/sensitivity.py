"""Secondary checks on elapsed time versus the fully written answer deadline."""

from .audit import KS, SEEDS, need
import csv, io, json, sys, zipfile
import numpy as np


def calculate(path):
    with zipfile.ZipFile(path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("timings.csv").decode())))
    idx = {(r["graph"], int(r["k"]), int(r["seed"]), r["arm"]): r for r in rows}
    need(len(rows) == len(idx) == 20736, "complete panel")
    names = sorted({r["graph"] for r in rows})
    need(
        len(names) == 576 and all(0 < float(r["last_ms"]) <= 500 for r in rows),
        "written within deadline",
    )
    result = dict(
        overrun=sum(float(r["elapsed_ms"]) > 500 for r in rows),
        missed_writes=sum(int(r["late"]) for r in rows),
        last_ms=max(float(r["last_ms"]) for r in rows),
    )
    for k in KS:

        def col(arm, t):
            return np.array(
                [
                    [float(idx[name, k, seed, arm][t]) for seed in SEEDS]
                    for name in names
                ]
            )

        data = result[str(k)] = dict(
            odd_created=int(np.sum(col("heat3", "odd_created")[:, 0] > 0)),
            degree3=float((col("heat3", "n3") / col("heat3", "n")).mean()),
        )
        for left, right in (
            ("heat3", "heat0"),
            ("heat3", "heat2"),
            ("heat3", "cyclic0"),
            ("heat3", "cyclic3"),
            ("cyclic3", "cyclic0"),
        ):
            diff = col(left, "value") - col(right, "value")
            d = diff * 100 / col(left, "m")
            both = (col(left, "elapsed_ms") <= 500) & (col(right, "elapsed_ms") <= 500)
            allpairs = both.all(1)
            data[left + "_" + right] = dict(
                extra_edges=float(diff.mean()),
                median=float(np.median(diff)),
                timely=int(both.sum()),
                timely_delta=float(d[both].mean()),
                complete=int(allpairs.sum()),
                complete_delta=float(d[allpairs].mean()),
            )
    return result


if __name__ == "__main__":
    print(json.dumps(calculate(sys.argv[1]), indent=2))
