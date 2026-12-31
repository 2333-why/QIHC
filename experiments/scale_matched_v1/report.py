"""Compute all five preregistered comparisons from the sealed 1024-lifts."""

from collections import defaultdict
from pathlib import Path
import numpy as np
from experiments.scale_cut_v1.engines import need, objective, restore
from experiments.scale_cut_v1 import study as base
from experiments.scale_transfer_v1.report import paired, adjust, save_table
from qihc.experiment_runtime.storage import digest
from .study import ROOT, K, SEEDS, BUDGETS, TESTS, trials
from .engines import SPECIAL, SINGLE, ARMS, BLOCK

FIELDS = (
    ("search", "solver"),
    ("total", "inclusive"),
    ("sample", "solver"),
    ("sample_total", "inclusive"),
)


def rows():
    for x, s, core, e, initial, arms in trials(True):
        truth = e.copy()
        truth[:, 2] = 1
        start = objective(restore(initial["x"], x["n"]), truth)
        for a, r in arms.items():
            for key, clock in FIELDS:
                if key not in r:
                    continue
                method = a + ("_sample" if key.startswith("sample") else "")
                for cap, y in zip(BUDGETS, r[key], strict=True):
                    cut = objective(restore(y["x"], x["n"]), truth)
                    yield dict(
                        template=x["template"],
                        instance=x["id"],
                        n=x["n"],
                        m=x["m"],
                        seed=s,
                        core=core,
                        method=method,
                        clock=clock,
                        cap_ms=cap,
                        initial=start,
                        model_value=y["v"],
                        cut=cut,
                        found_ms=y["ms"],
                    )


def absolute(trial):
    need(set(trial) == set(ARMS) | {a + "_sample" for a in BLOCK}, "all controls")
    best = max(trial[a] for a in SPECIAL)
    packed = max(trial[a] for a in SINGLE)
    return dict(
        **trial, special_best=best, packed_best=packed, augmented_best=max(best, packed)
    )


def aggregate(data):
    groups = defaultdict(lambda: defaultdict(dict))
    by = {}
    for r in data:
        k = (r["clock"], r["cap_ms"])
        u = (r["template"], r["seed"])
        dest = groups[k][u]
        need(r["method"] not in dest, "duplicate")
        dest[r["method"]] = r["cut"]
        need(
            by.setdefault(u, (r["m"], r["initial"])) == (r["m"], r["initial"]),
            "denominator",
        )
    names = sorted({z[0] for z in by})
    keys = [(name, s) for name in names for s in SEEDS]
    need(len(names) == 72 and sorted(by) == keys, "all seeds")
    need(
        set(groups) == {(c, t) for c in ("solver", "inclusive") for t in BUDGETS},
        "clocks",
    )
    initial = np.asarray([by[k][1] for k in keys])
    m = np.asarray([by[k][0] for k in keys])
    summaries = {}
    diffs = {}
    for (clock, t), trials in sorted(groups.items()):
        need(sorted(trials) == keys, "trial missing")
        a = [absolute(trials[k]) for k in keys]
        scores = {name: np.array([u[name] for u in a]) for name in a[0]}
        scores["start"] = initial
        summaries[f"{clock}-{t}"] = d = {}
        for name, v in scores.items():
            delta = scores["heat"] - v
            d[name] = dict(
                quality=float(np.mean(100 * v / m)),
                heat_wins=int(sum(delta > 0)),
                draws=int(sum(delta == 0)),
                heat_losses=int(sum(delta < 0)),
                improved=int(sum(v > initial)),
            )
            if clock == "inclusive":
                diffs[t, name] = (
                    (100 * delta / m).reshape((72, len(SEEDS))).mean(axis=1)
                )
    tests = {
        "special25": paired(diffs[25, "special_best"]),
        "augmented25": paired(diffs[25, "augmented_best"]),
        "short_minus_long": paired(
            diffs[25, "special_best"] - diffs[2000, "special_best"]
        ),
        "completion25": paired(diffs[25, "heat_sample"]),
        "metro25": paired(diffs[25, "metro"]),
    }
    need(tuple(tests) == TESTS, "tests")
    adjust(tests)
    return dict(groups=summaries, tests=tests)


def report():
    data = list(rows())
    out = aggregate(data)
    out.update(
        frozen=digest(ROOT / "frozen.json"),
        table=save_table(ROOT / "scores.csv", data),
        rows=len(data),
        source=digest(Path(__file__)),
    )
    print(
        "REPORT",
        base.seal(ROOT / "report.json", out),
        "points",
        len(data),
        "table",
        out["table"],
    )
    for key, r in out["tests"].items():
        print(key, r)


if __name__ == "__main__":
    report()
