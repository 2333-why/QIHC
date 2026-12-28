"""Scoring only. Require a complete, immutable prediction for every archived input."""

from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from experiments.confirm_v1.score import bits
from experiments.confirm_v1.common import MAN, OUT
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from .archive import getscore, TARGET, require, split, inputs, load, save, digest, BIND
from .projection import project
from .run import location, binding, ARMS

# First two comparisons are the primary pair. Others describe mechanisms.
PAIRS = [
    ("project", "compile"),
    ("memo_real", "old"),
    ("project", "wrong"),
    ("project", "semantic"),
    ("sym", "compile"),
    ("rows", "compile"),
    ("project_fixed", "plain_fixed"),
    ("late", "old"),
    ("joint_real", "old"),
    ("joint_real", "late"),
    ("joint_real", "memo_real"),
    ("joint_real", "plain_fixed"),
    ("joint_real", "project_fixed"),
    ("joint_real", "project"),
    ("witness", "memo_real"),
    ("witness", "joint_real"),
    ("memo_real", "plain_fixed"),
    ("memo_local", "old_local"),
    ("memo_rule", "old_rule"),
] + [
    (p + "_real", p + "_" + k)
    for p in ("memo", "joint")
    for k in ("local", "rule", "random", "swapped", "blind")
]


def canonical(m):
    if not m:
        return None
    o = m["objective"]
    return (
        [(v["name"], v["lower"], v["upper"]) for v in m["variables"]],
        o["sense"],
        o["linear"],
        sorted(o["quadratic"]),
        sorted((r["a"], r["op"], r["rhs"]) for r in m["constraints"]),
        m["logic"],
    )


def evaluate(c, ref, dec):
    ds = c["dataset"]
    cid = c["id"]
    change = dec["kind"]
    mm = load(OUT / "records/compile" / (cid + ".json"))["value"]["model"]
    yy, k = project(c["question"], mm)
    require(change == k, "type")
    z = canonical(ref["gold"])
    a = canonical(mm) == z
    b = canonical(yy) == z
    scores = {arm: [bits(ref, x) for x in dec["outputs"][arm]] for arm in ARMS}
    pt = getscore(47 if ds == "confirm" else 49, c)["scores"]
    route = getscore(48 if ds == "confirm" else 49, c)["scores"]
    for arm, key in [
        ("compile", "compile"),
        ("old", "real"),
        ("old_rule", "rule"),
        ("old_local", "local"),
        ("plain_fixed", "fixed"),
    ]:
        require(
            scores[arm] == (pt if key == "compile" else route)[key], cid + "." + arm
        )
    scores.update(
        semantic=pt["real" if ds == "confirm" else "witness"], draft=pt["fresh"]
    )
    scores.update(
        sym=scores["project" if change == "sym" else "compile"],
        rows=scores["project" if change in ("pair", "star") else "compile"],
    )
    return dict(
        id=cid,
        kind=change,
        original=int(a),
        projected=int(b),
        scores=scores,
        witness=sum(int(v["witness"]) for v in dec["meta"]),
        fill=sum(v["fill"] for v in dec["meta"]),
    )


def summarize(rows, main=False):
    cc, rr = zip(*rows)
    n = len(cc)
    scores = {k: np.asarray([r["scores"][k] for r in rr]) for k in rr[0]["scores"]}
    require(all(z.shape == (n, 3, 3) for z in scores.values()), "shape")
    res = dict(
        n=n,
        edits=dict(Counter(r["kind"] for r in rr)),
        literal_before=sum(r["original"] for r in rr),
        literal_after=sum(r["projected"] for r in rr),
        literal_lost=sum(r["original"] > r["projected"] for r in rr),
        triggers=sum(r["witness"] for r in rr),
        fill=sum(r["fill"] for r in rr),
        counts={k: v.sum((0, 1)).tolist()[:2] for k, v in scores.items()},
    )
    if main:
        res["by_seed"] = {k: v[:, :, 0].sum(0).tolist() for k, v in scores.items()}
        tests = {}
        for left, right in PAIRS:
            diff = scores[left][:, :, 0] - scores[right][:, :, 0]
            tests[left + "-" + right] = dict(
                paired(cc, diff.mean(1)),
                wins=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
            )
        res["contrasts"] = tests
    return res


def report():
    cases = inputs()
    f = TARGET / "frozen.json"
    frozen = load(f)
    require(frozen["version"] == binding(), "revision")
    for c, h in zip(cases, frozen["hashes"], strict=True):
        require(digest(location(c)) == h, c["id"])
    require(
        load(MAN)["references"] == digest(OUT / "references.json"), "reference drift"
    )
    refs = load(OUT / "references.json")
    groups = defaultdict(list)
    for j, c in enumerate(cases):
        ds = split(j, c)
        dec = load(location(c))
        require(dec["version"] == binding(), "revision")
        result = evaluate(c, refs[c["id"]], dec)
        labels = [ds, ds + "_" + c["family"], ds + "_" + c["stage"]]
        if c["dataset"] == "confirm":
            labels += ["full", "full_" + c["family"]]
        if c["family"] != "MAXCUT":
            labels.append(ds + "_without_cut")
        if c["family"] != "KP":
            labels.append(ds + "_without_kp")
        for group in labels:
            groups[group].append((c, result))
    summary = {
        k: summarize(
            v,
            k
            in (
                "full",
                "evaluation",
                "dev",
                "shift",
                "mutag",
                "evaluation_without_cut",
                "evaluation_without_kp",
            ),
        )
        for k, v in groups.items()
    }
    tests = summary["evaluation"]["contrasts"]
    holm([tests[x] for x in ("project-compile", "memo_real-old")])
    data = dict(
        manifest=BIND,
        decision_version=binding(),
        freeze=digest(f),
        seeds=[17, 29, 43],
        metrics=["optimal", "feasible"],
        groups=summary,
    )
    for name in ("evaluation", "dev", "full", "shift", "mutag"):
        print(name, summary[name]["counts"])
    print("primary", tests["project-compile"], tests["memo_real-old"])
    p = TARGET / "report.json"
    if p.exists():
        require(load(p) == data, "prior report differs")
    else:
        save(p, data)
    print("checked", len(cases), "cases", digest(p))
