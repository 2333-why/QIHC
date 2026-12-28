"""Read scores only after locking every decision."""

from collections import defaultdict
import numpy as np
from experiments.confirm_v1.common import MAN, OUT as SOURCE
from experiments.confirm_v1.score import bits
from experiments.contract_feedback_v1.archive import split
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .run import OUT, version, inputs, load, save, digest, require, dest, BIND

FULL = "fresh_post_program"
PRIM = ("sft_post_program", "fresh_raw_program", "fresh_post_fixed")
OTHER = (
    "fresh_post_memory",
    "fresh_post_random_mask",
    "fresh_post_pt",
    "fresh_post_pt_program",
    "fresh_post_uniform_program",
    "equal_post_program",
    "base_post_program",
    "sft_raw_fixed",
    "fresh_raw_fixed",
)


def summarize(pairs, more):
    cc, rr = zip(*pairs)
    vals = {k: np.array([r[k] for r in rr]) for k in rr[0]}
    require(all(a.shape == (len(cc), 3, 3) for a in vals.values()), "shape")
    g = dict(n=len(cc), counts={k: v.sum((0, 1)).tolist()[:2] for k, v in vals.items()})
    if more:
        g["seed_hits"] = {k: v[:, :, 0].sum(0).tolist() for k, v in vals.items()}
        tests = g["contrasts"] = {}
        for k in PRIM + OTHER:
            if k not in vals:
                continue
            d = vals[FULL][:, :, 0] - vals[k][:, :, 0]
            tests[k] = dict(
                paired(cc, d.mean(1)),
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
            )
    return g


def report():
    rows = inputs()
    f = OUT / "frozen.json"
    src = load(f)
    require(version() == src["version"], "version")
    for c, h in zip(rows, src["hashes"], strict=True):
        require(digest(dest(c)) == h, "changed decision")
    require(digest(SOURCE / "references.json") == load(MAN)["references"], "references")
    refs = load(SOURCE / "references.json")
    groups = defaultdict(list)
    for i, c in enumerate(rows):
        v = load(dest(c))["out"]
        ref = refs[c["id"]]
        s = {k: [bits(ref, x) for x in xs] for k, xs in v.items()}
        ds = split(i, c)
        keys = [ds, ds + "_" + c["family"], ds + "_" + c["stage"]]
        if c["dataset"] == "confirm":
            keys += ["full"]
        for t in ("MAXCUT", "KP"):
            if c["family"] != t:
                keys.append(ds + "_without_" + t)
        for k in keys:
            groups[k].append((c, s))
    g = {
        k: summarize(
            v,
            k
            in (
                "dev",
                "evaluation",
                "full",
                "shift",
                "mutag",
                "evaluation_without_KP",
                "evaluation_without_MAXCUT",
            ),
        )
        for k, v in groups.items()
    }
    contrasts = g["evaluation"]["contrasts"]
    holm([contrasts[k] for k in PRIM])
    res = dict(
        manifest=BIND,
        version=version(),
        freeze=digest(f),
        seeds=[17, 29, 43],
        metrics=["optimal", "feasible"],
        groups=g,
    )
    path = OUT / "report.json"
    if path.exists():
        require(load(path) == res, "prior score drift")
    else:
        save(path, res)
    print("complete", digest(path))
    print(g["evaluation"]["counts"])
    for k in PRIM:
        print(k, contrasts[k])
