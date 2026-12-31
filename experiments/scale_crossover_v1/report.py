"""Five paired comparisons for a matched two-sided readout."""

import numpy as np
from qihc.experiment_runtime.storage import digest
from experiments.scale_cut_v1.engines import need
from experiments.scale_transfer_v1.report import adjust, paired, save_table
from .study import base, M, ROOT, ARMS, CONTRASTS, GRAPHS, SEEDS, trials


def rows():
    for name, seed, core, e, _, table in trials():
        negative = int((e[:, 2] < 0).sum())
        for method, row in table.items():
            yield dict(
                graph=name,
                seed=seed,
                method=method,
                core=core,
                negative=negative,
                satisfied=negative + row["total"][0]["v"],
                solver=negative + row["search"][0]["v"],
                base=negative + row.get("base_total", row["total"])[0]["v"],
                visits=row["visits"],
                merges=row.get("merges", 0),
            )


def aggregate(data):
    order = [(t, s) for t in GRAPHS for s in SEEDS]
    table = {(r["graph"], r["seed"], r["method"]): r for r in data}
    need(len(table) == len(data) == len(order) * len(ARMS), "coverage")
    need(set(table) == {(*p, a) for p in order for a in ARMS}, "set")
    groups = {}
    vals = {}
    for a in ARMS:
        v = np.array([table[t, s, a]["satisfied"] for t, s in order])
        b = np.array([table[t, s, a]["base"] for t, s in order])
        need(np.all((v >= b) & (v <= M) & (b >= 0)), "record")
        vals[a] = v
        groups[a] = dict(
            quality=float(100 * v.mean() / M),
            extra_edges=float((v - b).mean()),
            extra_wins=int(sum(v > b)),
        )
    tests = {}
    counts = {}
    for key, (left, right) in CONTRASTS.items():
        delta = vals[left] - vals[right]
        effect = (100.0 * delta / M).reshape(len(GRAPHS), len(SEEDS)).mean(1)
        tests[key] = paired(effect)
        counts[key] = dict(
            left=left,
            right=right,
            wins=int(sum(delta > 0)),
            ties=int(sum(delta == 0)),
            losses=int(sum(delta < 0)),
            mean_edges=float(delta.mean()),
        )
    adjust(tests)
    return dict(groups=groups, tests=tests, counts=counts, rows=len(data))


def report():
    data = list(rows())
    results = aggregate(data)
    results.update(
        frozen=digest(ROOT / "frozen.json"), table=save_table(ROOT / "scores.csv", data)
    )
    print(base.stamp(), "REPORTED", base.seal(ROOT / "report.json", results))
    for k, c in results["tests"].items():
        print(k, c, results["counts"][k])


if __name__ == "__main__":
    report()
