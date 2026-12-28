"""Controlled comparisons; no target is needed until this stage."""

from collections import Counter, defaultdict
import numpy as np
from experiments.contract_feedback_v1.archive import split
from experiments.confirm_v1.score import bits
from experiments.confirm_v1.common import MAN, OUT as ARCHIVE
from experiments.public_control_v1.run import REF, LABEL
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .run import OUT, version, rows, digest, load, save, dest, parent, require, LOCKS


def summary(ps, stats):
    cases, records = zip(*ps)
    arrays = {k: np.array([r[k] for r in records]) for k in records[0]}
    g = dict(
        n=len(cases), counts={k: v.sum((0, 1)).tolist()[:2] for k, v in arrays.items()}
    )
    if stats:
        t = g["contrasts"] = {}
        for l, r in [
            ("both", "orig"),
            ("both", "single"),
            ("both", "block"),
            ("both", "pt"),
            ("single", "orig"),
            ("block", "orig"),
            ("semantic", "orig"),
            ("semantic", "listed"),
            ("semantic", "invert"),
        ]:
            if l not in arrays:
                continue
            d = arrays[l][:, :, 0] - arrays[r][:, :, 0]
            t[l + "-" + r] = dict(
                paired(cases, d.mean(1)),
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
            )
    return g


def report():
    f = OUT / "frozen.json"
    a = load(f)
    cc = rows()
    require(a["version"] == version(), "version")
    for c, h in zip(cc, a["hashes"], strict=True):
        require(digest(dest(c)) == h, "choices")
    require(
        digest(ARCHIVE / "references.json") == load(MAN)["references"], "references"
    )
    require(digest(REF / "manifest.json") == LABEL, "label manifest")
    files = load(REF / "manifest.json")["files"]
    refs = load(ARCHIVE / "references.json")
    groups = defaultdict(list)
    gate = Counter()
    for i, c in enumerate(cc):
        cid = c["id"]
        z = load(dest(c))
        raw = load(parent(c))["out"]
        out = dict(
            z["out"], orig=raw["fresh_post_program"], pt=raw["fresh_post_pt_program"]
        )
        if c["dataset"] == "nlco":
            k = "inputs/nlco/" + cid + ".json"
            require(digest(REF / k) == files[k], "labels")
            r = load(REF / k)["reference"]
            ref = dict(gold=r["gold"], optimum=r["ref"]["objective"])
            ds = "public"
            fam = cid.split("_")[1]
            if z["polarity"] is not None:
                gate[fam + "/" + str(z["polarity"])] += 1
        else:
            ref = refs[cid]
            ds = split(i, c)
            fam = c["family"]
        scores = {k: [bits(ref, x) for x in v] for k, v in out.items()}
        keys = [ds, ds + "_" + fam]
        if ds in ("dev", "evaluation"):
            keys.append("full")
        if fam != "KP":
            keys.append(ds + "_without_kp")
        for k in keys:
            groups[k].append((c, scores))
    results = {
        k: summary(
            ps,
            k
            in (
                "dev",
                "evaluation",
                "shift",
                "mutag",
                "public",
                "full",
                "public_MCP",
                "public_MIS",
            ),
        )
        for k, ps in groups.items()
    }
    holm([results[k]["contrasts"]["both-orig"] for k in ("evaluation", "public")])
    rec = dict(
        parent=list(LOCKS),
        code=version(),
        freeze=digest(f),
        groups=results,
        gate=dict(gate),
        seeds=[17, 29, 43],
        metrics=["optimal", "feasible"],
    )
    p = OUT / "report.json"
    if p.exists():
        require(load(p) == rec, "prior report")
    else:
        save(p, rec)
    print("complete", digest(p), gate)
    for k in ("evaluation", "shift", "mutag", "public"):
        print(k, results[k]["counts"])
    print(results["public"]["contrasts"]["semantic-orig"])
