"""Compare schedules on original tasks, grouping search seeds by question."""

from collections import defaultdict
import numpy as np
from experiments.order_envelope_v1.score import references, mark, paired, holm
from .run import OUT, path, bind, digest, value_digest, load, require, sealed
from .schedule import NAMES, PAIRS


def summarize(items, ds):
    cs = [c for c, _, _ in items]
    cov = [r["coverage"] for _, _, t in items for r in t if r["coverage"]]
    info = dict(n=len(cs), runs=len(cs) * 3, eligible_runs=len(cov))
    info["coverage"] = {
        a: {
            k: sum(x[a][k] for x in cov) for k in ("draws", "vertices", "unseen", "low")
        }
        for a in NAMES
    }
    for stage in ("pre",) if ds == "msrc" else ("pre", "final"):
        z = {
            a: np.array([[mark(c, ref, r[stage][a]) for r in t] for c, ref, t in items])
            for a in NAMES
        }
        scores = {
            k: dict(
                total=float(v[:, :, 0].sum()),
                mean=float(v[:, :, 0].mean()),
                feasible=int(v[:, :, 1].sum()),
                by_seed=v[:, :, 0].mean(axis=0).tolist(),
            )
            for k, v in z.items()
        }
        tests = {}
        for a, b in PAIRS:
            d = z[a][:, :, 0] - z[b][:, :, 0]
            tests[a + "_" + b] = dict(
                **paired(cs, d.mean(1)),
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
            )
        info[stage] = dict(scores=scores, tests=tests)
    return info


def report(mode):
    key, pin = bind(mode)
    f = OUT / mode / "frozen.json"
    lock = load(f)
    require(key == lock["key"] and set(pin) == set(lock["hashes"]), "version")
    inputs = {}
    for cid, h in lock["hashes"].items():
        p = path(mode, cid)
        require(digest(p) == h, "decision changed")
        z = load(p)
        require(
            z["task"]["version"] == value_digest(key)
            and z["task"]["parent"] == pin[cid]
            and z["task"]["id"] == cid
            and len(z["trials"]) == 3,
            "row",
        )
        inputs[cid] = z
    refs = references(mode)
    by = defaultdict(list)
    for cid, z in inputs.items():
        by[z["task"]["group"]].append((*refs[cid], z["trials"]))
    groups = {ds: summarize(rows, ds) for ds, rows in by.items()}
    if mode == "blind":
        holm(
            [
                t
                for stage in ("pre", "final")
                for t in groups["novel"][stage]["tests"].values()
            ]
        )
    out = sealed(OUT / mode / "report.json", dict(groups=groups, source=digest(f)))
    print("REPORT", mode, out)
    for ds, z in groups.items():
        print(
            ds,
            z["n"],
            "eligible",
            z["eligible_runs"],
            "misses",
            [z["coverage"][k]["unseen"] for k in NAMES],
        )
        for stage in ("pre", "final"):
            if stage in z:
                print(
                    stage,
                    [round(z[stage]["scores"][k]["mean"] * 100, 4) for k in NAMES],
                    [t.get("holm") for t in z[stage]["tests"].values()],
                )
