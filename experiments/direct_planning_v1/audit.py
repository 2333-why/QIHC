"""Reconstruct feasibility and value directly from the question payload.
No generated objective or generated constraint enters the check.
"""

import json, sys
from pathlib import Path
from experiments.blind_transfer_v1 import common as src, replay
from experiments.direct_comparison_v1 import direct
from experiments.confirm_v1.score import bits
from .run import OUT, MAN, require, digest, load, sealed, GUIDED


def payload_score(c, x, opt):
    if x is None:
        return 0, 0, 0.0
    n = len(c["variable_names"])
    require(len(x) == n and all(z in (0, 1) for z in x), "vector")
    p = json.loads(next(l for l in c["question"].splitlines() if l.startswith("{")))
    k = c["family"]
    val = sum(x)
    if k == "KP":
        ok = sum(a * b for a, b in zip(x, p["weights"], strict=True)) <= p["capacity"]
        val = sum(a * b for a, b in zip(x, p["values"], strict=True))
    else:
        edges = p["nonedges" if k == "MCP" else "undirected edges"]
        if k in ("MCP", "MIS"):
            ok = all(x[i] + x[j] <= 1 for i, j in edges)
        elif k == "MVC":
            ok = all(x[i] + x[j] >= 1 for i, j in edges)
        elif k == "MAXCUT":
            val = sum(x[i] != x[j] for i, j in edges)
            ok = True
        elif k == "MDS":
            covered = {i for i in range(n) if x[i]}
            for i, j in edges:
                if x[i]:
                    covered.add(j)
                if x[j]:
                    covered.add(i)
            ok = len(covered) == n
        else:
            raise ValueError(k)
    if not ok:
        return 0, 0, 0.0
    hit = int(val == opt)
    q = 1.0 if hit else opt / val if k in ("MVC", "MDS") else val / opt
    require(0 <= q <= 1, "value bound")
    return hit, 1, q


def fetch(tag):
    if tag == "guided":
        p = src.OUT / "reports/fresh.json"
        require(digest(p) == GUIDED, "search")
        d = replay.archive("fresh")
        require(load(p)["bound"]["decisions"] == digest(d), "decisions")
        return p, load(p)["rows"], d
    if tag == "plan":
        p = OUT / "report.json"
        d = OUT / "frozen.json"
        require(
            load(p)["rows"] == digest(OUT / "rows.json")
            and load(p)["frozen"] == digest(d),
            "plan",
        )
        return p, load(OUT / "rows.json"), d
    require(tag in direct.LANES, "label")
    p = direct.OUT / tag / "report.json"
    d = p.parent / "predictions/frozen.json"
    require(load(p)["source"] == digest(d), "assignment")
    return p, load(p)["rows"], d


def audit(tag):
    p, rows, d = fetch(tag)
    m, cs = src.inputs()
    require(
        digest(MAN) == direct.EXPECTED
        and m["references"] == digest(src.OUT / "references.json"),
        "references",
    )
    gold = load(src.OUT / "references.json")
    by_id = {c["id"]: c for c in cs}
    keys = load(d)["hashes"]
    want = {i for i, c in by_id.items() if tag != "plan" or c["dataset"] == "novel"}
    require(
        len(want) == len(rows) and want == set(keys) == {r["id"] for r in rows},
        "alignment",
    )
    counts = {}
    for r in rows:
        i = r["id"]
        c = by_id[i]
        path = (OUT / "predictions" if tag == "plan" else d.parent) / (i + ".json")
        require(digest(path) == keys[i], "record")
        z = load(path)
        if tag == "guided":
            xs = z["out"]["full"]
            hf = list(zip(r["hits"]["full"], r["feasible"]["full"], strict=True))
        else:
            xs = [direct.parse(c, z["value"]["raw"])["x"]]
            require(xs[0] == z["value"]["x"], "reparse")
            hf = [(r["hit"], r["feasible"])]
        for x, (h, f) in zip(xs, hf, strict=True):
            a, b, q = payload_score(c, x, gold[i]["optimum"])
            require(
                (a, b) == (h, f) == tuple(bits(gold[i], x)[:2]),
                "independent mismatch " + i,
            )
            for group in [c["dataset"], c["dataset"] + "." + c["family"]]:
                rec = counts.setdefault(
                    group, dict(n=0, feasible=0, hit=0, quality_sum=0.0)
                )
                rec["n"] += 1
                rec["feasible"] += b
                rec["hit"] += a
                rec["quality_sum"] += q
    for v in counts.values():
        v["quality"] = v["quality_sum"] / v["n"]
    h = sealed(
        OUT / "audit" / (tag + ".json"),
        dict(tag=tag, source=digest(p), audit=digest(Path(__file__)), counts=counts),
    )
    print(tag, h, counts["novel"], flush=True)


if __name__ == "__main__":
    for label in sys.argv[1:]:
        audit(label)
