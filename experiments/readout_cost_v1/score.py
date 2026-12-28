"""Measure prefix and restored terminal quality after the timed choices are frozen."""

from collections import defaultdict

import numpy as np

from experiments.full_policy_v1.score import (
    MAN,
    ARCHIVE,
    REF,
    LABEL,
    bits,
    split,
    holm,
    paired,
)
from .run import (
    OUT,
    ARMS,
    EXPECTED,
    rows,
    version,
    digest,
    load,
    save,
    dest,
    require,
    SEEDS,
    PIN,
)


def timings(a, ref):
    flat = a.ravel()
    quantiles = np.quantile(flat / 1e6, [0.25, 0.50, 0.75])
    return dict(
        quartiles_ms=quantiles.tolist(),
        total_seconds=float(flat.sum() / 1e9),
        paired_median_ratio=float(np.median(a / ref)),
        total_ratio=float(a.sum() / ref.sum()),
    )


def summarize(items):
    cases, trials, refs = zip(*items, strict=True)
    n = len(cases)
    require(all(len(row) == len(SEEDS) for row in trials), "seeds")
    strict = sum(t["strict"] for row in trials for t in row)
    g = dict(n=n, strict=strict, tied=n * len(SEEDS) - strict)
    for key, clock in [("pre", "prefix_ns"), ("final", "total_ns")]:
        arrays = {
            name: np.array(
                [
                    [bits(ref, t["arms"][name][key]) for t in row]
                    for row, ref in zip(trials, refs, strict=True)
                ]
            )
            for name in ARMS
        }
        duration = {
            name: np.array(
                [[t["arms"][name][clock] for t in row] for row in trials],
                dtype=np.int64,
            )
            for name in ARMS
        }
        require(all(a.shape == (n, 3, 3) for a in arrays.values()), "score shape")
        require(all((t > 0).all() for t in duration.values()), "clock")
        scores = g[key] = dict(
            counts={name: a.sum((0, 1)).tolist()[:2] for name, a in arrays.items()},
            by_seed={name: a[:, :, 0].sum(0).tolist() for name, a in arrays.items()},
            timing={
                name: timings(t, duration["sampled"]) for name, t in duration.items()
            },
            contrasts={},
        )
        for name in ARMS[1:]:
            delta = arrays["conditional"][:, :, 0] - arrays[name][:, :, 0]
            scores["contrasts"][name] = dict(
                paired(cases, delta.mean(1)),
                wins=int((delta > 0).sum()),
                losses=int((delta < 0).sum()),
            )
    return g


def report():
    frozen = OUT / "frozen.json"
    fr = load(frozen)
    require(fr["code"] == version(), "version")
    index = fr["hashes"]
    require(len(index) == sum(EXPECTED.values()), "coverage")
    require(
        digest(ARCHIVE / "references.json") == load(MAN)["references"], "references"
    )
    require(digest(REF / "manifest.json") == LABEL, "public manifest")
    refs = load(ARCHIVE / "references.json")
    files = load(REF / "manifest.json")["files"]
    groups = defaultdict(list)
    for i, c in enumerate(rows()):
        cid = c["id"]
        if cid not in index:
            continue
        require(digest(dest(c)) == index[cid], "decision")
        record = load(dest(c))
        if c["dataset"] == "nlco":
            k = "inputs/nlco/" + cid + ".json"
            require(digest(REF / k) == files[k], "label")
            t = load(REF / k)["reference"]
            ref = dict(gold=t["gold"], optimum=t["ref"]["objective"])
            group = "public"
        else:
            group = split(i, c)
            ref = refs[cid]
        require(group == record["group"] and record["code"] == fr["code"], "group")
        groups[group].append((c, record["trials"], ref))
    require({k: len(v) for k, v in groups.items()} == EXPECTED, "group sizes")
    result = {k: summarize(v) for k, v in groups.items()}
    holm([g["final"]["contrasts"]["longer"] for g in result.values()])
    r = dict(
        parent=PIN,
        code=version(),
        freeze=digest(frozen),
        seeds=list(SEEDS),
        metrics=["optimal", "feasible"],
        groups=result,
    )
    p = OUT / "report.json"
    if p.exists():
        require(load(p) == r, "previous report differs")
    else:
        save(p, r)
    print("complete", digest(p))
    for k, g in result.items():
        print(k, g["strict"], g["tied"], g["final"]["counts"])
        print("longer", g["final"]["contrasts"]["longer"])
        for group in ["pre", "final"]:
            print(
                group,
                {
                    name: round(t["quartiles_ms"][1], 3)
                    for name, t in g[group]["timing"].items()
                },
            )
