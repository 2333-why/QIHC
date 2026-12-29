"""Paired changes in recoverable formulation fields on the locked New questions."""

import json
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from experiments.blind_transfer_v1 import common as b, replay
from experiments.contract_feedback_v1.projection import project
from experiments.contract_feedback_v1.report import canonical
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from qihc.experiment_runtime.storage import load, value_digest, worker_lock, digest

ROOT = b.BASE / "results"
OUT = ROOT / "E005-1.126_repairability"
DOC = Path(__file__).resolve().parents[2] / "docs/experiments/E005_posttraining"
MAN = "82a6882d6ac1fe79f2c5f3285c369782d551327c4492825df38de1b772c16fcb"
require = b.require
PANEL = {"q32": [17], "q4": [17, 29, 43], "llama": [17]}


def paths(panel, seed, arm):
    if panel == "llama":
        root = ROOT / "E005-1.101_llama" / arm
        sig = load(DOC / ("E005-1.101_" + arm + "_20261229_001.json"))["report"]
        return root / "predictions", root / "decisions", root / "report.json", sig
    if panel == "q32":
        root = b.OUT
        tag = "fresh" if arm == "guided" else arm
        sig = load(DOC / "E005-1.71_summary_20261229_007.json")["reports"][tag]
    else:
        root = ROOT / "E005-1.78_student" / str(seed)
        tag = arm
        sig = load(DOC / "E005-1.78_summary_20261229_001.json")["inputs"][
            str(seed) + "." + tag
        ]
    return (
        root / "predictions" / tag,
        root / "decisions" / tag,
        root / "reports" / (tag + ".json"),
        sig,
    )


def cut_fields(c, raw, gold):
    n = len(c["variable_names"])
    pairs = json.loads(
        next(line for line in c["question"].splitlines() if line.startswith("{"))
    )["undirected edges"]
    edges = {tuple(sorted(e)) for e in pairs}
    require(
        len(pairs) == len(edges) and all(0 <= i < j < n for i, j in edges), "edge list"
    )
    degree = [0] * n
    for i, j in edges:
        degree[i] += 1
        degree[j] += 1
    q = sorted([[i, j, -2] for i, j in edges])
    require(
        dict(gold["objective"], quadratic=sorted(gold["objective"]["quadratic"]))
        == dict(sense="max", linear=degree, quadratic=q)
        and not gold["constraints"]
        and not gold["logic"],
        "cut reference",
    )
    if raw is None:
        return dict(
            edges=0,
            pairs=0,
            degree=0,
            linear_only=0,
            bad_degrees=0,
            missing=0,
            extra=0,
            units=0,
        )
    o = raw["objective"]
    e = {tuple(sorted((i, j))) for i, j, w in o["quadratic"] if w != 0}
    pairs = int(sorted(o["quadratic"]) == q)
    exact = int(o["linear"] == degree)
    ok = canonical(raw)
    linear_only = not exact and (ok[:2] + ok[3:]) == (
        canonical(gold)[:2] + canonical(gold)[3:]
    )
    diff = np.asarray(o["linear"]) - degree
    return dict(
        edges=int(e == edges),
        pairs=pairs,
        degree=exact,
        linear_only=int(linear_only),
        bad_degrees=int(np.count_nonzero(diff)),
        units=int(np.abs(diff).sum()),
        missing=len(edges - e),
        extra=len(e - edges),
    )


def audit(c, orig, ref, p, d, ph, dh):
    i = c["id"]
    a = p / (i + ".json")
    f = d / (i + ".json")
    require(digest(a) == ph and digest(f) == dh, "case file")
    z = load(a)
    choice = load(f)
    require(
        choice["case"] == z["case_id"] == orig["id"] == i
        and choice["prediction"] == ph,
        "case binding",
    )
    raw = z["value"]["model"]
    post, kind = project(c["question"], raw)
    gold = ref["gold"]
    pre = int(canonical(raw) == canonical(gold))
    after = int(canonical(post) == canonical(gold))
    require(
        kind == choice["kind"] and value_digest(post) == choice["model"], "feedback"
    )
    require(
        (raw is not None, pre, after)
        == (orig["valid"], orig["raw_match"], orig["post_match"]),
        "mismatch",
    )
    out = dict(
        id=i,
        family=c["family"],
        n=orig["n"],
        valid=int(raw is not None),
        before=pre,
        after=after,
        recovery=after - pre,
        raw=sum(orig["hits"]["raw"]),
        full=sum(orig["hits"]["full"]),
    )
    if c["family"] == "MAXCUT":
        out.update(cut_fields(c, raw, gold))
        if out["linear_only"]:
            require(after and not pre, "correct interactions should suffice")
    return out


def source(p, s, a, cs, refs, pool):
    x, y, rf, h = paths(p, s, a)
    require(digest(rf) == h, "report hash")
    r = load(rf)
    meta = r.get("bound", r)
    pm = x / "frozen.json"
    dm = y / "frozen.json"
    require(digest(dm) == meta.get("decisions", meta.get("source")), "decisions")
    z = load(dm)
    bnd = z.get("lock", z.get("binding"))
    require(
        digest(pm) in (bnd.get("source"), bnd.get("tables"), bnd.get("predictions"))
        and bnd["solver"] == replay.version(),
        "predictions",
    )
    expect = load(pm)["hashes"]
    orig = {v["id"]: v for v in r["rows"]}

    def one(c):
        i = c["id"]
        return audit(c, orig[i], refs[i], x, y, expect[i], z["hashes"][i])

    return h, list(pool.map(one, cs))


def totals(rows):
    return {
        k: sum(v[k] for v in rows)
        for k in rows[0]
        if k not in ("family", "n", "id") and all(k in z for z in rows)
    }


def state(r):
    if not r["valid"]:
        return "parse_failure"
    if r["before"]:
        return "match" if r["after"] else "lost"
    return "recovered" if r["after"] else "residual"


def analyze(cs, data):
    out = {}
    family = []
    cases = [dict(id=c["id"]) for c in cs]
    for p, seeds in PANEL.items():
        groups = {a: [data[f"{p}.{s}.{a}"] for s in seeds] for a in ("sft", "guided")}
        for grp in groups.values():
            require(
                all([v["id"] for v in z] == [c["id"] for c in cs] for z in grp),
                "case order",
            )
        old, new = ([v for seed in groups[a] for v in seed] for a in ("sft", "guided"))

        def panel(a, b):
            return dict(
                n=len(a),
                sft=totals(a),
                guided=totals(b),
                changes=dict(
                    Counter(
                        state(u) + "->" + state(v) for u, v in zip(a, b, strict=True)
                    )
                ),
            )

        results = dict(all=panel(old, new))
        for name in sorted(set(c["family"] for c in cs)):
            results[name] = panel(
                *[[r for r in z if r["family"] == name] for z in (old, new)]
            )
        tests = {}
        for key in ("before", "after", "recovery"):
            d = np.array(
                [v[key] - u[key] for u, v in zip(old, new, strict=True)], dtype=int
            )
            test = paired(cases, d.reshape(len(seeds), len(cs)).mean(0))
            tests[key] = dict(change=int(d.sum()), **test)
            family.append(tests[key])
        out[p] = dict(groups=results, tests=tests)
    require(len(family) == 9, "family")
    holm(family)
    return out


def main():
    require(
        digest(b.MAN) == MAN
        and digest(b.OUT / "references.json") == load(b.MAN)["references"],
        "cohort",
    )
    refs = load(b.OUT / "references.json")
    cs = [c for c in b.inputs()[1] if c["dataset"] == "novel"]
    require(
        len(cs) == 432 and set(Counter(c["family"] for c in cs).values()) == {72},
        "cohort",
    )
    d, h = {}, {}
    with ThreadPoolExecutor(6) as pool:
        for p, seeds in PANEL.items():
            for s in seeds:
                for a in ("sft", "guided"):
                    k = f"{p}.{s}.{a}"
                    h[k], d[k] = source(p, s, a, cs, refs, pool)
                    print("READ", k, len(d[k]), flush=True)
    z = analyze(cs, d)
    sig = replay.sealed(OUT / "rows.json", d)
    obj = dict(manifest=MAN, code=digest(Path(__file__)), sources=h, rows=sig, panels=z)
    print("REPORT", replay.sealed(OUT / "report.json", obj), sig)
    for p, v in z.items():
        print(p, v["groups"]["MAXCUT"])


if __name__ == "__main__":
    with worker_lock(OUT / "worker.lock"):
        main()
