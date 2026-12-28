"""Check a sufficient condition for exact transfer and separate pre/post-repair outcomes."""

from collections import Counter, defaultdict
from pathlib import Path
from experiments.contract_feedback_v1.report import canonical
from experiments.full_policy_v1.score import MAN, ARCHIVE, REF, LABEL, bits
from .run import (
    OUT,
    BEFORE,
    previous,
    EXPECTED,
    PIN,
    SEEDS,
    version,
    rows,
    models,
    bindings,
    eligible,
    split,
    dest,
    digest,
    load,
    save,
    require,
)


def changes(entry, ref, section):
    a, b = [bits(ref, entry["arms"][k][section]) for k in ("conditional", "sampled")]
    return dict(
        read_hits=a[0],
        sample_hits=b[0],
        wins=int(a[0] > b[0]),
        losses=int(a[0] < b[0]),
        read_feasible=a[1],
        sample_feasible=b[1],
    )


def audit():
    freeze = OUT / "frozen.json"
    base = BEFORE / "frozen.json"
    parent = load(freeze)
    require(parent["code"] == version() and digest(base) == PIN, "frozen inputs")
    require(
        digest(ARCHIVE / "references.json") == load(MAN)["references"], "references"
    )
    require(digest(REF / "manifest.json") == LABEL, "public manifest")
    refs = load(ARCHIVE / "references.json")
    files = load(REF / "manifest.json")["files"]
    totals = defaultdict(Counter)
    subgroup = defaultdict(lambda: defaultdict(Counter))
    seen = set()
    for i, (c, hashes, h) in enumerate(
        zip(rows(), bindings(), load(base)["hashes"], strict=True)
    ):
        group = "public" if c["dataset"] == "nlco" else split(i, c)
        if group not in EXPECTED:
            continue
        cid = c["id"]
        if group == "public":
            k = "inputs/nlco/" + cid + ".json"
            require(digest(REF / k) == files[k], "label")
            t = load(REF / k)["reference"]
            ref = dict(gold=t["gold"], optimum=t["ref"]["objective"])
        else:
            ref = refs[cid]
        require(digest(previous(c)) == h, "prior record")
        ms = models(c, hashes)
        target = canonical(ref["gold"])
        t = totals[group]
        t["n"] += 1
        for name in ("sft", "fresh"):
            a = canonical(ms[name + "_raw"])
            b = canonical(ms[name + "_post"])
            t[name + "_raw"] += int(a == target)
            t[name + "_post"] += int(b == target)
            t[name + "_edits"] += int(a != b)
            t[name + "_lost"] += int(a == target and b != target)
            t[name + "_gained"] += int(a != target and b == target)
        if eligible(ms["fresh_post"]) is None:
            continue
        require(
            cid in parent["hashes"] and digest(dest(c)) == parent["hashes"][cid],
            "record",
        )
        seen.add(cid)
        ok = canonical(ms["fresh_post"]) == target
        block = subgroup[group]["matched" if ok else "other"]
        block["n"] += 1
        trials = load(dest(c))["trials"]
        require(len(trials) == len(SEEDS), "seeds")
        for trial in trials:
            block["strict"] += int(trial["strict"])
            for stage in ("pre", "final"):
                delta = changes(trial, ref, stage)
                if ok and stage == "pre":
                    require(
                        delta["losses"] == 0
                        and delta["read_feasible"] >= delta["sample_feasible"],
                        "exact transfer",
                    )
                block.update({stage + "_" + k: v for k, v in delta.items()})
    require(seen == set(parent["hashes"]), "complete")
    require(
        {k: sum(row["n"] for row in d.values()) for k, d in subgroup.items()}
        == EXPECTED,
        "sizes",
    )
    require(totals["evaluation"]["n"] == 912 and totals["public"]["n"] == 780, "suites")
    r = dict(
        parent=PIN,
        code=digest(Path(__file__)),
        freeze=digest(freeze),
        all=totals,
        active=subgroup,
    )
    out = OUT / "audit.json"
    if out.exists():
        require(load(out) == r, "changed audit")
    else:
        save(out, r)
    print("audited", digest(out))
    for group, d in totals.items():
        print(group, dict(d))
        for name, b in subgroup[group].items():
            print(name, dict(b))


if __name__ == "__main__":
    audit()
