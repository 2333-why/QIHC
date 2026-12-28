"""Labels enter only after freezing. Cross-check the original public optimum counts."""

from collections import Counter, defaultdict
from experiments.confirm_v1.score import bits
from experiments.program_control_v1.score import summarize, PRIM, holm
from .run import (
    OUT,
    REF,
    LABEL,
    SOURCE,
    OLD,
    inputs,
    version,
    load,
    save,
    digest,
    dest,
    require,
)


def report():
    rows = inputs()
    f = OUT / "frozen.json"
    state = load(f)
    require(version() == state["version"], "version")
    for c, h in zip(rows, state["hashes"], strict=True):
        require(digest(dest(c)) == h, "decisions")
    require(digest(REF / "manifest.json") == LABEL, "labels")
    files = load(REF / "manifest.json")["files"]
    gs = defaultdict(list)
    kinds = Counter()
    for c in rows:
        k = "inputs/nlco/" + c["id"] + ".json"
        require(digest(REF / k) == files[k], "reference")
        raw = load(REF / k)["reference"]
        require(raw["ref"]["optimality_proven"], "optimum")
        ref = dict(gold=raw["gold"], optimum=raw["ref"]["objective"])
        r = load(dest(c))
        kinds[r["kinds"]["fresh"]] += 1
        s = {key: [bits(ref, x) for x in v] for key, v in r["out"].items()}
        fam = c["id"].split("_")[1]
        for key in ("public", c["stage"], fam):
            gs[key].append((c, s))
        if fam != "MAXCUT":
            gs["without_cut"].append((c, s))
    g = {
        k: summarize(v, k in ("public", "main", "scale", "without_cut"))
        for k, v in gs.items()
    }
    t = g["public"]["contrasts"]
    holm([t[k] for k in PRIM])
    historic = load(OLD / "E005-1.30/report.json")
    require(historic["manifest"] == SOURCE, "history")
    base = historic["results"]["nlco"]["pbit"]["metrics"]
    for k, tag in [("T01", "base"), ("T02", "sft"), ("T06", "equal"), ("T09", "fresh")]:
        key = tag + "_raw_fixed"
        hits = g["public"]["counts"][key][0]
        hits17 = g["public"]["seed_hits"][key][0]
        print(key, hits, hits17, round(base[k]["hit"] * 2340), base[k]["hits17"])
        require(
            (hits, hits17) == (round(base[k]["hit"] * 2340), base[k]["hits17"]),
            "baseline mismatch",
        )
    out = dict(
        manifest=SOURCE,
        labels=LABEL,
        decision_version=version(),
        freeze=digest(f),
        edits=dict(kinds),
        seeds=[17, 29, 43],
        metrics=["optimal", "feasible"],
        groups=g,
    )
    p = OUT / "report.json"
    if p.exists():
        require(load(p) == out, "changed prior report")
    else:
        save(p, out)
    print("complete", digest(p), kinds)
    print(g["public"]["counts"])
    for k in PRIM:
        print(k, t[k])
