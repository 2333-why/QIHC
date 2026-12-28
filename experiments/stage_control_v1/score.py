"""Use only frozen predictions, with paired tests over a six-comparison family."""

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
from .run import OUT, SEEDS, PIN, rows, dest, version, load, save, digest, require

PRIMARY = {
    "both": ("aligned", "both_swap"),
    "memory": ("aligned", "memory"),
    "diversity": ("diverse", "aligned"),
}
DIAGNOSTIC = {
    "prefix": ("pre", "pre_swap"),
    "only_front": ("aligned", "front_swap"),
    "only_end": ("aligned", "end_swap"),
    "diverse_vs_memory": ("diverse", "memory"),
}


def report():
    f = OUT / "frozen.json"
    data = load(f)
    cs = rows()
    require(data["code"] == version(), "revision")
    for c, h in zip(cs, data["hashes"], strict=True):
        require(digest(dest(c)) == h, "decision hash")
    require(
        digest(ARCHIVE / "references.json") == load(MAN)["references"], "references"
    )
    require(digest(REF / "manifest.json") == LABEL, "public reference lock")
    refs = load(ARCHIVE / "references.json")
    files = load(REF / "manifest.json")["files"]
    groups = defaultdict(list)
    for i, c in enumerate(cs):
        cid = c["id"]
        if c["dataset"] == "nlco":
            k = "inputs/nlco/" + cid + ".json"
            require(digest(REF / k) == files[k], "label")
            row = load(REF / k)["reference"]
            ref = dict(gold=row["gold"], optimum=row["ref"]["objective"])
            ds, fam = "public", cid.split("_")[1]
        else:
            ref, ds, fam = refs[cid], split(i, c), c["family"]
        x = load(dest(c))
        z = {k: [bits(ref, y) for y in ys] for k, ys in x["out"].items()}
        for k in (ds, ds + "_" + fam):
            groups[k].append((c, x["block"], z))
    result = {}
    for k, values in groups.items():
        cases, active, zs = zip(*values, strict=True)
        arrays = {key: np.asarray([z[key] for z in zs]) for key in zs[0]}
        require(
            all(a.shape == (len(cases), len(SEEDS), 3) for a in arrays.values()),
            "shape",
        )
        g = result[k] = dict(
            n=len(cases),
            active=sum(active),
            counts={key: a.sum((0, 1)).tolist()[:2] for key, a in arrays.items()},
        )
        if k not in ("evaluation", "public", "dev", "shift", "mutag"):
            continue
        g["by_seed"] = {key: a[:, :, 0].sum(0).tolist() for key, a in arrays.items()}
        ct = g["contrasts"] = {}
        for key, (left, right) in {**PRIMARY, **DIAGNOSTIC}.items():
            d = arrays[left][:, :, 0] - arrays[right][:, :, 0]
            ct[key] = dict(
                paired(cases, d.mean(1)),
                left=left,
                right=right,
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
            )
    holm([result[k]["contrasts"][a] for k in ("evaluation", "public") for a in PRIMARY])
    r = dict(
        parent=PIN,
        code=version(),
        freeze=digest(f),
        groups=result,
        seeds=list(SEEDS),
        metrics=["optimal", "feasible"],
    )
    p = OUT / "report.json"
    if p.exists():
        require(load(p) == r, "previous report differs")
    else:
        save(p, r)
    print("complete", digest(p))
    for k in ("evaluation", "public", "shift", "mutag"):
        print(k, result[k]["counts"])
