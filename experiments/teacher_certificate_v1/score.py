"""Match the deployed locator, not just the number of retained cards."""

from collections import Counter, defaultdict
import json
import numpy as np
from transformers import AutoTokenizer
from qihc.modeling.active_protocol_v2 import compact
from experiments.posttraining_v1.data import target
from experiments.pbit_joint_v1.modeling import token_weights
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .run import (
    records,
    OUT,
    HERE,
    SOURCES,
    data,
    common,
    name,
    digest,
    load,
    require,
    sealed,
    value_digest,
)


def mask(tok, ans, m, g, cards):
    return {i for i, w in enumerate(token_weights(tok, ans, m, g, cards)) if w > 1}


def fragments(tok, ans, g, selected):
    obj = compact(g)
    fragments = []
    for k in selected:
        part = obj["objective"] if k < 0 else obj["constraints"][k]
        s = json.dumps(part, ensure_ascii=False, separators=(",", ":"))
        if ans.count(s) == 1:
            j = ans.index(s)
            fragments.append((j, j + len(s)))
    offsets = tok(ans, add_special_tokens=False, return_offsets_mapping=True)[
        "offset_mapping"
    ]
    return {
        i
        for i, (a, b) in enumerate(offsets)
        if any(a < right and b > left for left, right in fragments)
    }


def check(index, row, replay, cache, tok):
    cid = row["case"]["id"]
    g, m = row["gold"], row["candidate"]
    audit = replay["audit"]
    a = target(g)
    upper = fragments(tok, a, g, audit["possible"])
    exact = mask(tok, a, m, g, audit["cards"])
    require(
        exact == fragments(tok, a, g, audit["reachable"]) and exact <= upper, "oracle"
    )
    ids = tok.encode(a, add_special_tokens=False)
    streams = {"original": row["cards"], **row["source"]}
    meta = {}
    for k, cards in streams.items():
        positions = mask(tok, a, m, g, cards)
        used = replay["keep"][k]
        short = mask(tok, a, m, g, [cards[i] for i in used])
        require(positions == short and positions <= exact, "witness mask")
        if cache is not None and k == "original":
            require(
                cid == cache["id"]
                and ids == cache["ids"]
                and sorted(positions) == cache["up"],
                "frozen training change",
            )
        meta[k] = dict(
            cards=len(cards),
            keep=len(used),
            marked=len(positions),
            hash=value_digest(sorted(positions)),
            strict=positions == upper,
        )
    parent = cid.split("__")[0]
    kind = "parent" if parent == cid else cid.split("__")[1].split("_")[0]
    return dict(
        index=index,
        origin=parent,
        kind=kind,
        valid=m is not None,
        states=audit["total"],
        both=audit["both"],
        tokens=len(ids),
        upper=len(upper),
        exact=len(exact),
        sources=meta,
    )


def aggregate(rows):
    positive = [r for r in rows if r["exact"]]
    result = dict(
        n=len(rows),
        valid=sum(r["valid"] for r in rows),
        states=sum(r["states"] for r in rows),
        reachable=len(positive),
        tokens=sum(r["tokens"] for r in rows),
        upper=sum(r["upper"] for r in rows),
        exact=sum(r["exact"] for r in rows),
        loose=sum(r["upper"] > r["exact"] for r in rows),
    )
    info = {}
    for k in ("original", *SOURCES):
        zs = [r["sources"][k] for r in rows]
        data = dict(
            cards=sum(x["cards"] for x in zs),
            keep=sum(x["keep"] for x in zs),
            marked=sum(x["marked"] for x in zs),
            nonempty=sum(x["marked"] > 0 for x in zs),
            exhaust=sum(r["sources"][k]["marked"] == r["exact"] for r in positive),
            static_stop=sum(r["sources"][k]["strict"] for r in positive),
            recall=(
                float(
                    np.mean([r["sources"][k]["marked"] / r["exact"] for r in positive])
                )
                if positive
                else None
            ),
        )
        info[k] = data
    result["sources"] = info
    return result


def grouped(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["exact"] > 0:
            groups[r["origin"]].append(
                [r["sources"][k]["marked"] / r["exact"] for k in SOURCES]
            )
    cases = [dict(id=i) for i in groups]
    x = np.array([np.mean(v, axis=0) for v in groups.values()])
    effects = {k: paired(cases, x[:, -1] - x[:, j]) for j, k in enumerate(SOURCES[:-1])}
    holm(list(effects.values()))
    return dict(
        parents=len(cases),
        mean=dict(zip(SOURCES, x.mean(axis=0).tolist(), strict=True)),
        effects=effects,
    )


def report():
    rows, key = records()
    p = OUT / "frozen.json"
    frozen = load(p)
    require(frozen["key"] == key, "parent")
    checks = []
    for i, (r, h) in enumerate(zip(rows, frozen["hashes"], strict=True)):
        f = name(i)
        require(digest(f) == h, "modified report")
        replay = load(f)
        require(
            replay["meta"]
            == dict(index=i, id=r["case"]["id"], key=key, row=value_digest(r)),
            "binding",
        )
        checks.append(replay)
    results = {}
    for tag, model in (("4b", data.SMALL), ("32b", common.CHECKPOINTS["fresh"])):
        tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
        cache = load(data.DATA) if tag == "4b" else [None] * len(rows)
        summary = [
            check(i, r, z, c, tok)
            for i, (r, z, c) in enumerate(zip(rows, checks, cache, strict=True))
        ]
        require(
            Counter(r["kind"] for r in summary) == dict(parent=90, clamp=180, cost=90),
            "partition",
        )
        require(
            Counter(r["origin"] for r in summary).most_common()[-1][1] == 4
            and len({r["origin"] for r in summary}) == 90,
            "clusters",
        )
        by = {
            k: aggregate([r for r in summary if r["kind"] == k])
            for k in ("parent", "clamp", "cost")
        }
        info = aggregate(summary)
        result = dict(
            all=info,
            by=by,
            comparison=grouped(summary),
            positions=value_digest(summary),
        )
        results[tag] = result
        print(
            tag,
            info["states"],
            info["upper"],
            info["exact"],
            info["reachable"],
            info["sources"]["original"],
            result["comparison"]["mean"],
            flush=True,
        )
        sealed(OUT / ("audit-" + tag + ".json"), summary)
    same = results["4b"] == results["32b"]
    print(
        "REPORT",
        same,
        sealed(
            OUT / "report.json",
            dict(
                version=digest(HERE / "score.py"),
                parent=digest(p),
                models=results,
                identical=same,
            ),
        ),
    )


if __name__ == "__main__":
    report()
