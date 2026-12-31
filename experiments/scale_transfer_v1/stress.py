"""Post hoc leverage check on the original 512-lift measurement (solver clock)."""

import argparse
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import json

from .audit import Source, GENERAL, SEEDS, check, pinned_inputs


def group(rows):
    diffs = [a - b for a, b in rows]
    return dict(
        positions=len(diffs),
        heat=float(sum(a for a, b in rows) / len(rows)),
        general=float(sum(b for a, b in rows) / len(rows)),
        gap_pp=float(sum(diffs) / len(diffs)),
        wins=sum(d > 0 for d in diffs),
        ties=sum(d == 0 for d in diffs),
        losses=sum(d < 0 for d in diffs),
    )


def stress(src):
    base = pinned_inputs(src)
    names = {t + "x512" for t in base}
    expected = {(t, s) for t in names for s in SEEDS}
    mismatch = {
        key
        for key in expected
        if any(w != 1 for w in base[key[0].split("x")[0]][2].values())
    }
    stopped = set()
    seen = set()
    for r in src.rows("scale_runs"):
        if r["method"] != "scip" or r["instance"] not in names:
            continue
        key = (r["instance"], int(r["seed"]))
        check(key not in seen, "SCIP row")
        seen.add(key)
        if r["exit_status"] == "EXTERNAL_STOP":
            stopped.add(key)
    check(seen == expected, "stop ledger coverage")
    points = defaultdict(dict)
    methods = {"heat", *GENERAL}
    for r in src.rows("scale_points"):
        method = r["method"]
        if (
            r["instance"] not in names
            or method not in methods
            or r["clock"] != "solver"
            or int(r["cap_ms"]) != 2000
        ):
            continue
        key = (r["instance"], int(r["seed"]))
        check(method not in points[key], "duplicate")
        m = 512 * len(base[key[0].split("x")[0]][2])
        check(0 <= int(r["cut"]) <= m, "cut range")
        points[key][method] = Fraction(100 * int(r["cut"]), m)
    check(
        set(points) == expected and all(set(v) == methods for v in points.values()),
        "coverage",
    )
    g = {key: (v["heat"], max(v[a] for a in GENERAL)) for key, v in points.items()}

    def subset(skip):
        return group([values for key, values in g.items() if key not in skip])

    def favorable(keys):
        return group([(a, 100 if key in keys else b) for key, (a, b) in g.items()])

    joint = stopped | mismatch
    return dict(
        nonunit=sorted({t for t, s in mismatch}),
        altered=len(mismatch),
        stopped=len(stopped),
        overlap=len(stopped & mismatch),
        union=len(joint),
        full=subset(set()),
        exact_weights=subset(mismatch),
        exact_weights_no_stop=subset(joint),
        full_credit_nonunit=favorable(mismatch),
        full_credit_stop=favorable(stopped),
        full_credit_union=favorable(joint),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    args = cli.parse_args()
    print(json.dumps(stress(Source(args.evidence)), indent=2))
