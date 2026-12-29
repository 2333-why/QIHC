"""Original task evaluation of three readouts on the same trajectories."""

from collections import defaultdict
import numpy as np
from experiments.full_policy_v1.score import (
    MAN,
    ARCHIVE,
    REF,
    LABEL,
    bits,
    holm,
    paired,
)
from experiments.msrc_cover_v1.score import stats, target, valid
from .run import (
    OUT,
    history,
    image,
    blind,
    frozen,
    load,
    digest,
    require,
    path,
    bind,
    value_digest,
)
from .envelope import LABELS


def references(mode):
    if mode == "blind":
        m, cs = blind.inputs()
        p = blind.OUT / "references.json"
        require(digest(p) == m["references"], "blind reference")
        refs = load(p)
        return {c["id"]: (c, refs[c["id"]]) for c in cs}
    require(
        digest(ARCHIVE / "references.json") == load(MAN)["references"], "references"
    )
    require(digest(REF / "manifest.json") == LABEL, "public manifest")
    refs = load(ARCHIVE / "references.json")
    files = load(REF / "manifest.json")["files"]
    result = {}
    for c in history.rows():
        cid = c["id"]
        if c["dataset"] == "nlco":
            k = "inputs/nlco/" + cid + ".json"
            require(digest(REF / k) == files[k], "public input")
            t = load(REF / k)["reference"]
            ref = dict(gold=t["gold"], optimum=t["ref"]["objective"])
        else:
            ref = refs[cid]
        result[cid] = (c, ref)
    for c in image.cases():
        t = load(target(c))
        valid(c, t)
        result[c["id"]] = (c, t)
    return result


def mark(c, ref, x):
    if "gold" in ref:
        return bits(ref, x)[:2]
    v, f = stats(c, x)
    return [0 if v else ref["objective"] / f, int(not v)]


def summarize(items, group):
    cases = [c for c, _, _ in items]
    trials = [t for _, _, row in items for t in row]
    eligible = [t for t in trials if t["eligible"]]
    info = dict(
        n=len(items),
        runs=len(trials),
        eligible_runs=len(eligible),
        decisions=len(eligible) * 16 * 37,
        observed=sum(r["transition_wins"] for r in eligible),
        expected=sum(r["expected"] for r in eligible),
        record_beyond_order=sum(r["extra"] for r in eligible),
        order_over_sample=sum(r["recover"] for r in eligible),
    )
    for stage in ("pre",) if group == "msrc" else ("pre", "final"):
        a = {
            k: np.array(
                [[mark(c, ref, r[stage][k]) for r in row] for c, ref, row in items]
            )
            for k in LABELS
        }
        rates = {
            k: dict(
                total=float(v[:, :, 0].sum()),
                feasible=int(v[:, :, 1].sum()),
                mean=float(v[:, :, 0].mean()),
                by_seed=v[:, :, 0].mean(axis=0).tolist(),
            )
            for k, v in a.items()
        }
        d = a["conditional"][:, :, 0] - a["ordered"][:, :, 0]
        test = dict(
            **paired(cases, d.mean(1)),
            gains=int((d > 0).sum()),
            losses=int((d < 0).sum()),
        )
        info[stage] = dict(scores=rates, test=test)
    return info


def report(mode):
    p = OUT / mode / "frozen.json"
    f = load(p)
    key = bind(mode)
    require(f["key"] == key, "code")
    rows = []
    for cid, h in f["hashes"].items():
        d = path(mode, cid)
        require(digest(d) == h, "change")
        rec = load(d)
        require(
            rec["task"]["id"] == cid
            and rec["task"]["rev"] == value_digest(key)
            and len(rec["trials"]) == 3,
            "binding",
        )
        rows.append((cid, rec))
    refs = references(mode)
    by = defaultdict(list)
    for cid, r in rows:
        by[r["task"]["group"]].append((*refs[cid], r["trials"]))
    groups = {ds: summarize(items, ds) for ds, items in by.items()}
    if mode == "history":
        holm([groups[d]["pre"]["test"] for d in ("evaluation", "public", "msrc")])
    else:
        holm([groups["novel"][k]["test"] for k in ("pre", "final")])
    sha = frozen.sealed(
        OUT / mode / "report.json", dict(groups=groups, source=digest(p))
    )
    print("REPORT", mode, sha)
    for ds, r in groups.items():
        print(
            ds, r["n"], r["record_beyond_order"], r["observed"], round(r["expected"], 1)
        )
        for k in ("pre", "final"):
            if k in r:
                t = r[k]["test"]
                print(
                    k,
                    [round(r[k]["scores"][z]["mean"] * 100, 4) for z in LABELS],
                    t.get("holm"),
                    t["gains"],
                    t["losses"],
                )
