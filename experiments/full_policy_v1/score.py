"""Primary and component contrasts with a single, six-comparison family."""

from collections import Counter, defaultdict
import numpy as np
from experiments.confirm_v1.common import MAN, OUT as ARCHIVE
from experiments.confirm_v1.score import bits
from experiments.contract_feedback_v1.archive import split
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from experiments.public_control_v1.run import REF, LABEL
from .run import OUT, version, dest, load, save, digest, rows, require, PIN

PRIMARY = ["sft_post", "fresh_raw", "fresh_post_local"]


def summarize(pairs, test):
    cases, zs, status = zip(*pairs, strict=True)
    n = len(cases)
    arrays = {k: np.asarray([z[k] for z in zs]) for k in zs[0]}
    require(all(x.shape == (n, 3, 3) for x in arrays.values()), "shape")
    g = dict(
        n=n,
        counts={k: v.sum((0, 1)).tolist()[:2] for k, v in arrays.items()},
        highs=dict(Counter(status)),
        exact=int(arrays["exact"][:, 0, 0].sum()),
    )
    if test:
        g["by_seed"] = {k: v[:, :, 0].sum(0).tolist() for k, v in arrays.items()}
        ct = g["contrasts"] = {}
        for key, v in arrays.items():
            if key == "fresh_post":
                continue
            d = arrays["fresh_post"][:, :, 0] - v[:, :, 0]
            ct[key] = dict(
                paired(cases, d.mean(1)),
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
            )
    return g


def report():
    f = OUT / "frozen.json"
    data = load(f)
    cs = rows()
    require(data["version"] == version(), "revision")
    for c, h in zip(cs, data["hashes"], strict=True):
        require(digest(dest(c)) == h, "decision hash")
    require(
        digest(ARCHIVE / "references.json") == load(MAN)["references"], "references"
    )
    require(digest(REF / "manifest.json") == LABEL, "label manifest")
    refs = load(ARCHIVE / "references.json")
    files = load(REF / "manifest.json")["files"]
    groups = defaultdict(list)
    for i, c in enumerate(cs):
        cid = c["id"]
        if c["dataset"] == "nlco":
            k = "inputs/nlco/" + cid + ".json"
            require(digest(REF / k) == files[k], "public labels")
            r = load(REF / k)["reference"]
            ref = dict(gold=r["gold"], optimum=r["ref"]["objective"])
            ds = "public"
            family = cid.split("_")[1]
        else:
            ref = refs[cid]
            ds = split(i, c)
            family = c["family"]
        raw = load(dest(c))
        scores = {k: [bits(ref, x) for x in xs] for k, xs in raw["out"].items()}
        scores["exact"] = [bits(ref, raw["exact"])] * 3
        keys = [ds, ds + "_" + family, ds + "_" + c["stage"]]
        if ds in ("dev", "evaluation"):
            keys.append("full")
        for t in ("MAXCUT", "KP", "MCP"):
            if family != t:
                keys.append(ds + "_without_" + t)
        for k in keys:
            groups[k].append((c, scores, raw["status"]))
    results = {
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
        [results[k]["contrasts"][c] for k in ("evaluation", "public") for c in PRIMARY]
    )
    r = dict(
        parent=PIN,
        code=version(),
        freeze=digest(f),
        groups=results,
        seeds=[17, 29, 43],
        metrics=["optimal", "feasible"],
    )
    p = OUT / "report.json"
    if p.exists():
        require(load(p) == r, "prior report differs")
    else:
        save(p, r)
    print("complete", digest(p))
    for k in ("evaluation", "public", "shift", "mutag"):
        print(k, results[k]["counts"], results[k]["highs"])
