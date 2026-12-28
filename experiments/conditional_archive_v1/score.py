"""Reuse E005-1.63 scoring on the newly frozen decisions."""

from collections import defaultdict
from experiments.full_policy_v1.score import (
    MAN,
    ARCHIVE,
    REF,
    LABEL,
    bits,
    split,
    summarize,
    holm,
    PRIMARY,
)
from .run import (
    OUT,
    BEFORE,
    PIN,
    rows,
    dest,
    previous,
    version,
    load,
    save,
    digest,
    require,
)


def report():
    f = OUT / "frozen.json"
    data = load(f)
    cs = rows()
    require(data["version"] == version(), "revision")
    old = BEFORE / "frozen.json"
    require(digest(old) == PIN, "prior freeze")
    for c, h, h0 in zip(cs, data["hashes"], load(old)["hashes"], strict=True):
        require(digest(dest(c)) == h and digest(previous(c)) == h0, "decision hash")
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
            r = load(REF / k)["reference"]
            ref = dict(gold=r["gold"], optimum=r["ref"]["objective"])
            ds, family = "public", cid.split("_")[1]
        else:
            ref, ds, family = refs[cid], split(i, c), c["family"]
        raw = load(dest(c))["out"]
        old_row = load(previous(c))
        scores = {k: [bits(ref, x) for x in v] for k, v in raw.items()}
        scores["exact"] = [bits(ref, old_row["exact"])] * 3
        keys = [ds, ds + "_" + family, ds + "_" + c["stage"]]
        if ds in ("dev", "evaluation"):
            keys.append("full")
        for t in ("MAXCUT", "KP", "MCP"):
            if family != t:
                keys.append(ds + "_without_" + t)
        for k in keys:
            groups[k].append((c, scores, old_row["status"]))
    g = {
        k: summarize(
            v,
            k
            in (
                "evaluation",
                "dev",
                "full",
                "public",
                "shift",
                "mutag",
                "evaluation_without_MAXCUT",
                "evaluation_without_KP",
                "public_without_MCP",
            ),
        )
        for k, v in groups.items()
    }
    holm(
        [
            g[k]["contrasts"][c]
            for k in ("evaluation", "public")
            for c in PRIMARY + ["sampled"]
        ]
    )
    r = dict(
        parent=PIN,
        code=version(),
        freeze=digest(f),
        groups=g,
        seeds=[17, 29, 43],
        metrics=["optimal", "feasible"],
    )
    p = OUT / "report.json"
    if p.exists():
        require(load(p) == r, "previous report differs")
    else:
        save(p, r)
    print("complete", digest(p))
    for k in ("evaluation", "public", "shift", "mutag"):
        print(k, g[k]["counts"])
