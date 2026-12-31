"""Score every planned graph and contrast, in a locked paired design."""

from pathlib import Path
from collections import defaultdict
import numpy as np
from qihc.experiment_runtime.storage import digest
from experiments.scale_cut_v1.engines import need
from experiments.scale_cut_v1.study import seal
from experiments.scale_transfer_v1.report import paired, adjust, save_table
from experiments.scale_matched_v1 import engines as site
from .graphs import PAIRS, KINDS, M
from .study import SEEDS, BUDGETS, ROOT, ARMS, TESTS, trials
from .engines import OBS

CLOCKS = (("solver", "search", ""), ("inclusive", "total", "_total"))
CONTROLS = dict(
    best3=site.SPECIAL, best7=(*site.SPECIAL, *site.SINGLE), best9=site.ARMS
)


def scores():
    for t, k, s, core, meta, first, arms in trials():
        for a, row in arms.items():
            for clock, field, suffix in CLOCKS:
                for j, cap in enumerate(BUDGETS):
                    x = row[field][j]
                    same = row["base" + suffix][j]["v"] if a in OBS else None
                    pool = row["pool" + suffix][j]["v"] if a in OBS else None
                    yield dict(
                        pair=t,
                        topology=k,
                        seed=s,
                        core=core,
                        method=a,
                        clock=clock,
                        cap_ms=cap,
                        negative=meta["negative"],
                        squares=meta["squares"][k],
                        initial=first["v"],
                        cut=x["v"],
                        satisfied=meta["negative"] + x["v"],
                        same_chain=same,
                        extra=pool,
                        found_ms=x["ms"],
                        init_ms=first["warm_ms"],
                        assembly_ms=row["prep_ms"],
                        elapsed_ms=row["solve_ms"],
                        visits=row["visits"],
                        merges=row.get("merges"),
                        joint_wins=row.get("joint_wins"),
                    )


def aggregate(data):
    g = defaultdict(lambda: defaultdict(dict))
    for r in data:
        block = g[r["topology"], r["clock"], r["cap_ms"]][r["pair"], r["seed"]]
        a = r["method"]
        need(
            a not in block and r["satisfied"] == r["negative"] + r["cut"],
            "duplicate or inconsistent",
        )
        block[a] = r["satisfied"]
        start = r["initial"] + r["negative"]
        need(block.setdefault("start", start) == start, "same start")
        if a in OBS:
            need(r["cut"] == max(r["same_chain"], r["extra"]), "wrong archive")
            block[a + "_base"] = r["same_chain"] + r["negative"]
    keys = [(t, s) for t in PAIRS for s in SEEDS]
    need(
        set(g) == {(k, c, d) for k in KINDS for c, _, _ in CLOCKS for d in BUDGETS},
        "conditions",
    )
    groups = {}
    effects = {}
    expected = {*ARMS, "start", *(m + "_base" for m in OBS)}
    for (k, c, d), table in sorted(g.items()):
        need(
            sorted(table) == keys and all(set(v) == expected for v in table.values()),
            "coverage",
        )
        values = {a: np.asarray([table[i][a] for i in keys]) for a in sorted(expected)}
        for label, methods in CONTROLS.items():
            values[label] = np.maximum.reduce([values[m] for m in methods])
        groups[f"{k}-{c}-{d}"] = z = {}
        for a, v in values.items():
            diff = values["joined"] - v
            z[a] = dict(
                quality=float(100 * v.mean() / M),
                wins=int(np.sum(diff > 0)),
                ties=int(np.sum(diff == 0)),
                losses=int(np.sum(diff < 0)),
                mean_edges=float(diff.mean()),
                median_edges=float(np.median(diff)),
            )
            if c == "inclusive" and d == 2000:
                effects[k, a] = (
                    (100.0 * diff / M).reshape(len(PAIRS), len(SEEDS)).mean(1)
                )
    delta = effects["grid", "heat"]
    ctrl = effects["shuffle", "heat"]
    tests = dict(
        grid_heat=paired(delta),
        grid_best9=paired(effects["grid", "best9"]),
        interaction=paired(delta - ctrl),
        grid_fixed_side=paired(effects["grid", "fixed_side"]),
        grid_metro_joined=paired(effects["grid", "metro_joined"]),
        grid_sa_joined=paired(effects["grid", "sa_joined"]),
        shuffle_heat=paired(ctrl),
    )
    need(tuple(tests) == TESTS, "test family")
    adjust(tests)
    return dict(groups=groups, tests=tests)


def report():
    data = list(scores())
    out = aggregate(data)
    out.update(
        frozen=digest(ROOT / "frozen.json"),
        table=save_table(ROOT / "scores.csv", data),
        source=digest(Path(__file__)),
        rows=len(data),
    )
    print(
        "REPORT",
        seal(ROOT / "report.json", out),
        "points",
        len(data),
        "table",
        out["table"],
    )
    for key, v in out["tests"].items():
        print(key, v)


if __name__ == "__main__":
    report()
