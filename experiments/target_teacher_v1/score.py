"""Read the attainable masks after sampling, then pair by training example."""

from collections import Counter
import numpy as np
from transformers import AutoTokenizer
from experiments.teacher_certificate_v1 import run as exact
from experiments.teacher_certificate_v1.score import mask, target
from experiments.teacher_certificate_v1.oracle import verify, first_hits
from experiments.blind_training_v1.data import SMALL
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .run import (
    inputs,
    OUT,
    HERE,
    name,
    SEEDS,
    ARMS,
    require,
    load,
    digest,
    sealed,
    value_digest,
)


def summarize(rows, primary=False):
    denom = np.asarray([r["denom"] for r in rows])[:, None]
    a = {k: np.asarray([r["hits"][k] for r in rows]) for k in ARMS}
    pct = {k: v / denom for k, v in a.items()}
    methods = {}
    for k, x in pct.items():
        methods[k] = dict(
            mean=float(x.mean()),
            by_seed=x.mean(0).tolist(),
            micro=float(a[k].sum() / (denom.sum() * 3)),
            exhaust=(x == 1).sum(0).tolist(),
            tokens=a[k].sum(0).tolist(),
            any=(x > 0).sum(0).tolist(),
        )
    tests = {}
    if primary:
        cases = [dict(id=str(r["i"])) for r in rows]
        tests = {
            k: paired(cases, (pct["direct_heat"] - pct[k]).mean(1)) for k in ARMS[:-1]
        }
        holm(list(tests.values()))
    return dict(n=len(rows), tokens=int(denom.sum()), methods=methods, tests=tests)


def report():
    records, key = inputs()
    f = OUT / "frozen.json"
    lock = load(f)
    require(lock["key"] == key, "code")
    paths = []
    for j, ((cid, m, g), h) in enumerate(zip(records, lock["hashes"], strict=True)):
        require(digest(name(j)) == h, "decision hash")
        z = load(name(j))
        require(
            z["meta"] == dict(index=j, id=cid, models=value_digest([m, g]), code=key),
            "case",
        )
        paths.append(z["trials"])
    parent = exact.OUT / "frozen.json"
    require(
        digest(parent)
        == "4c321b6803953dadcf689b72b660af7e3a72cefd075015761a09a4189ea2a57f",
        "exact masks",
    )
    pins = load(parent)["hashes"]
    tok = AutoTokenizer.from_pretrained(SMALL, local_files_only=True)
    previous, _ = exact.records()
    rows = []
    charges = Counter()
    sizes = Counter()
    for i, ((cid, m, g), trials) in enumerate(zip(records, paths, strict=True)):
        old = exact.name(i)
        require(digest(old) == pins[i] and load(old)["meta"]["id"] == cid, "parent")
        if m is None:
            require(not trials, "invalid")
            continue
        require(len(trials) == len(SEEDS), "seeds")
        ans = target(g)
        denom = mask(tok, ans, m, g, load(old)["audit"]["cards"])
        original = mask(tok, ans, m, g, previous[i]["cards"])
        hits = {a: [] for a in ARMS}
        for trial in trials:
            for a in ARMS:
                item = trial[a]
                cards = item["cards"]
                require(item["states"] == 1536, "budget")
                charges[a] += item["states"]
                sizes[a] += len(cards)
                for card in cards:
                    verify(m, g, card)
                pos = mask(tok, ans, m, g, cards) if cards else set()
                require(pos <= denom, "oracle bound")
                hits[a].append(len(pos))
        if denom:
            kind = "parent" if "__" not in cid else cid.split("__")[1].split("_")[0]
            rows.append(
                dict(i=i, kind=kind, hits=hits, denom=len(denom), gap=original != denom)
            )
    groups = {"all": summarize(rows), "gap": summarize([r for r in rows if r["gap"]])}
    for k in ("parent", "clamp", "cost"):
        groups[k] = summarize([r for r in rows if r["kind"] == k], k == "parent")
    require(
        [groups[k]["n"] for k in ("all", "gap", "parent", "clamp", "cost")]
        == [304, 11, 34, 180, 90],
        "populations",
    )
    record = dict(
        groups=groups,
        states=dict(charges),
        counts=dict(sizes),
        parent=digest(f),
        score=digest(HERE / "score.py"),
        rows=rows,
    )
    print("REPORT", sealed(OUT / "report.json", record))
    for group, v in groups.items():
        print(group, v["n"], [round(v["methods"][a]["mean"] * 100, 3) for a in ARMS])
    print({k: round(t["holm"], 5) for k, t in groups["parent"]["tests"].items()})
