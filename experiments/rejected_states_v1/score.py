"""Use exhaustive masks for the original training set and the 15-bit diagnostic."""

import numpy as np
from transformers import AutoTokenizer
from experiments.teacher_certificate_v1 import run as exact
from experiments.teacher_certificate_v1.oracle import oracle, missing, verify
from experiments.teacher_certificate_v1.score import (
    target,
    mask,
    fragments,
    paired,
    holm,
)
from experiments.blind_training_v1.data import SMALL
from .run import (
    OUT,
    HERE,
    inputs,
    name,
    require,
    load,
    digest,
    frozen,
    supported,
    value_digest,
)
from .paths import ARMS


def mark(mode, i, row, trials, tok):
    cid, d, g, group, _ = row
    n = len(g["variables"])
    detail = mode == "train" or (group == "novel" and n == 15)
    if not trials:
        require(not supported(d, g), "missing")
        return dict(
            i=i,
            n=n,
            group=group,
            valid=False,
            upper=0,
            exact=0 if detail else None,
            hits={k: [0] * 3 for k in ARMS},
        )
    require(len(trials) == 3, "trials")
    ans = target(g)
    upper = fragments(
        tok, ans, g, missing(d, g) + ([-1] if d["objective"] != g["objective"] else [])
    )
    reachable = None
    if detail:
        cert = oracle(d, g)
        reachable = mask(tok, ans, d, g, cert["cards"])
        require(reachable <= upper, "bound")
    hits = {a: [] for a in ARMS}
    for run in trials:
        sets = {}
        for a in ARMS:
            cards = run[a]
            for card in cards:
                verify(d, g, card)
            seen = mask(tok, ans, d, g, cards) if cards else set()
            require(
                seen <= upper and (reachable is None or seen <= reachable), "false mark"
            )
            sets[a] = seen
            hits[a].append(len(seen))
        require(sets["last"] <= sets["visited"] <= sets["all"], "nested masks")
    return dict(
        i=i,
        n=n,
        group=group,
        valid=True,
        upper=len(upper),
        exact=len(reachable) if detail else None,
        hits=hits,
    )


def summarize(rows, pin, test):
    count = np.array([r[pin] for r in rows])[:, None]
    scores = {k: np.array([r["hits"][k] for r in rows]) for k in ARMS}
    fractions = {k: x / np.maximum(count, 1) for k, x in scores.items()}
    results = {}
    for k, x in fractions.items():
        results[k] = dict(
            mean=float(x.mean()),
            by_seed=x.mean(0).tolist(),
            count=scores[k].sum(0).tolist(),
            micro=float(scores[k].sum() / max(3 * count.sum(), 1)),
            nonzero=int((x > 0).sum()),
            complete=int(((count > 0) & (scores[k] == count)).sum()),
        )
    tests = {}
    if test:
        cs = [dict(id=str(r["i"])) for r in rows]
        for k in ("visited", "last", "uniform", "greedy"):
            d = (fractions["all"] - fractions[k]).mean(1)
            tests[k] = paired(cs, d)
        holm(list(tests.values()))
    return dict(
        n=len(rows),
        valid=sum(r["valid"] for r in rows),
        denom=int(count.sum()),
        positive=int((count > 0).sum()),
        methods=results,
        tests=tests,
    )


def report(mode):
    cases, key = inputs(mode)
    f = OUT / mode / "frozen.json"
    seal = load(f)
    require(key == seal["key"], "version")
    tok = AutoTokenizer.from_pretrained(SMALL, local_files_only=True)
    rows = []
    for i, (r, h) in enumerate(zip(cases, seal["hashes"], strict=True)):
        p = name(mode, i)
        require(digest(p) == h, "changed")
        x = load(p)
        require(
            x["meta"]
            == dict(
                i=i,
                id=r[0],
                group=r[3],
                version=value_digest(key),
                row=value_digest([r[1], r[2]]),
            ),
            "row",
        )
        rows.append(mark(mode, i, r, x["entries"], tok))
    if mode == "train":
        groups = {
            k: summarize(
                [r for r in rows if r["exact"] and (k == "all" or k == r["group"])],
                "exact",
                False,
            )
            for k in ("all", "parent", "variant")
        }
        require(
            groups["parent"]["n"] == 34 and groups["all"]["denom"] == 27882,
            "training certificate",
        )
    else:
        groups = {
            k: summarize([r for r in rows if r["group"] == k], "upper", k == "novel")
            for k in ("novel", "coil")
        }
        small = [r for r in rows if r["exact"] is not None]
        require(len(small) == 144, "15-bit subset")
        groups["small"] = summarize(small, "exact", False)
        eligible = [r for r in small if r["exact"]]
        if eligible:
            groups["eligible"] = summarize(eligible, "exact", False)
    out = dict(
        groups=groups, source=digest(f), version=digest(HERE / "score.py"), rows=rows
    )
    print("REPORT", frozen.sealed(OUT / mode / "report.json", out))
    for k, z in groups.items():
        print(k, z["positive"], [round(z["methods"][a]["mean"] * 100, 3) for a in ARMS])


if __name__ == "__main__":
    raise RuntimeError("use run.sh report train or run.sh report sft")
