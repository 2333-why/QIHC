"""Score the closed set. Predictions and all choices precede loading targets."""

from collections import defaultdict
import numpy as np
from experiments.confirm_v1.common import OUT as SOURCE, MAN
from experiments.confirm_v1.score import bits
from experiments.confirm_v1.infer import path
from experiments.contract_feedback_v1.report import canonical
from experiments.contract_feedback_v1.archive import getscore
from experiments.contract_feedback_v1.projection import project
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .run import (
    OUT,
    code,
    inputs,
    require,
    digest,
    dest,
    save,
    load,
    split,
    location,
    POLICIES,
    BIND,
    FIRST,
    TARGET,
)

MATCHES = [
    ("real", t)
    for t in (
        "memory",
        "single",
        "local",
        "rule",
        "random",
        "blind",
        "swapped",
        "project_pt",
        "fixed",
        "plain",
        "original",
    )
]
TRAIN = (
    [("post_fresh", t) for t in ("post_sft", "post_equal", "post_base", "raw_fresh")]
    + [("post_" + t, "raw_" + t) for t in ("sft", "base", "equal")]
    + [("raw_fresh", "raw_sft")]
)


def one(c, ref):
    y = load(dest(c))
    first = load(location(c))
    z = first["outputs"]
    values = {}
    widths = []
    same = {}
    if y["alternatives"]:
        initial = getscore(46, c)["scores"]
        for a, row in y["alternatives"].items():
            m = load(path(a, c))["value"]["model"]
            v, k = project(c["question"], m)
            require(k == row["edit"], "change")
            values["raw_" + a] = initial["real" if a == "fresh" else a]
            values["post_" + a] = (
                values["raw_" + a]
                if row["out"] is None
                else [bits(ref, x) for x in row["out"]]
            )
            for name, program in (("raw", m), ("post", v)):
                same[name + "_" + a] = int(canonical(program) == canonical(ref["gold"]))
    for orig, new in dict(
        joint_real="memory",
        project="project_pt",
        project_fixed="fixed",
        plain_fixed="plain",
        old="original",
    ).items():
        values[new] = [bits(ref, x) for x in z[orig]]
    for k in (*POLICIES, "single"):
        values[k] = [bits(ref, v["out"][k] if v else None) for v in y["choices"]]
    for v in y["choices"]:
        if v:
            widths.extend(v["width"])
    return dict(values=values, same=same, widths=widths)


def group(data, stats):
    cases, rows = zip(*data)
    v = {k: np.array([row["values"][k] for row in rows]) for k in rows[0]["values"]}
    widths = [w for r in rows for w in r["widths"]]
    g = dict(
        n=len(cases),
        literal={k: sum(r["same"][k] for r in rows) for k in rows[0]["same"]},
        mean_width=np.mean(widths),
        counts={k: a.sum((0, 1)).tolist()[:2] for k, a in v.items()},
    )
    if not stats:
        return g
    g["by_seed"] = {k: a[:, :, 0].sum(0).tolist() for k, a in v.items()}
    ct = g["contrasts"] = {}
    for l, r in MATCHES + TRAIN:
        if l not in v:
            continue
        d = v[l][:, :, 0] - v[r][:, :, 0]
        ct[l + "-" + r] = dict(
            paired(cases, d.mean(1)), wins=int((d > 0).sum()), losses=int((d < 0).sum())
        )
    return g


def report():
    p = OUT / "frozen.json"
    data = load(p)
    require(code() == data["version"], "revision")
    require(digest(TARGET / "frozen.json") == FIRST, "changed parent")
    cases = inputs()
    for c, h, h0 in zip(
        cases, data["hashes"], load(TARGET / "frozen.json")["hashes"], strict=True
    ):
        require(digest(dest(c)) == h and digest(location(c)) == h0, "changed choice")
    require(load(MAN)["references"] == digest(SOURCE / "references.json"), "references")
    refs = load(SOURCE / "references.json")
    grouped = defaultdict(list)
    for i, c in enumerate(cases):
        a = one(c, refs[c["id"]])
        ds = split(i, c)
        keys = [ds, ds + "_" + c["family"], ds + "_" + c["stage"]]
        if c["dataset"] == "confirm":
            keys += ["full"]
        for t in ("KP", "MAXCUT"):
            if c["family"] != t:
                keys += [ds + "_without_" + t]
        for k in keys:
            grouped[k].append((c, a))
    summary = {
        k: group(
            x,
            k
            in (
                "full",
                "evaluation",
                "dev",
                "shift",
                "mutag",
                "evaluation_without_KP",
                "evaluation_without_MAXCUT",
            ),
        )
        for k, x in grouped.items()
    }
    tests = summary["evaluation"]["contrasts"]
    holm([tests[k] for k in ("post_fresh-post_sft", "real-memory")])
    result = dict(
        manifest=BIND,
        parent=FIRST,
        freeze=digest(p),
        version=code(),
        seeds=[17, 29, 43],
        metrics=["optimal", "feasible"],
        groups=summary,
    )
    path_out = OUT / "report.json"
    if path_out.exists():
        require(load(path_out) == result, "prior report differs")
    else:
        save(path_out, result)
    print("complete", digest(path_out))
    print(summary["evaluation"]["counts"])
    for k in ("post_fresh-post_sft", "real-memory"):
        print(k, tests[k])
