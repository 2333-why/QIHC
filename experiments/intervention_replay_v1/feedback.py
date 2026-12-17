"""E005-1.31. Score withheld candidate edits separately from repair of invalid drafts."""

from collections import Counter
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    value_digest,
    worker_lock,
)
from .shared import RESULTS, DEST, contrast, version

OUT = DEST / "feedback"
HIST = RESULTS / "E005-1.28-30_paper"
MAN = "321cffff5aa7afa59b5f220cd61afb58c2f79dea58cf7e64f655328df5cb6ac1"
TAGS = ("pt/17", "pt/29", "pt/43", "scip/17")


@lru_cache(None)
def refs():
    from experiments.sampler_transfer_v1 import run

    return load(run.RUN / "manifest.json")["files"]


def solve_new(c, model, h):
    from experiments.paper_v1.score import (
        parent,
        endpoints,
        evaluate_one,
        seed_for,
        native,
    )

    p = parent.file("inputs", c)
    if digest(p) != refs()[str(p.relative_to(parent.RUN))]:
        raise ValueError("reference changed")
    ref = load(p)["reference"]
    dest = OUT / "rescore" / c["id"] / h
    spec = dest / "model.json"
    save(spec, {"model": model})
    scores = {}
    for tag in TAGS:
        method, seed = tag.split("/")
        if method == "pt":
            ep = dict(x=endpoints(model, "pt", c["id"], int(seed))["repaired"])
        else:
            dcp = c["dataset"] == "dcp"
            ep = native(
                spec,
                dest / "scip.json",
                "scip",
                17 if dcp else seed_for(c["id"], "terminal"),
                traced=not dcp,
            )
        scores[tag] = evaluate_one(c, ref, ep)
    save(dest / "scores.json", scores)
    return scores


def case(c):
    name = c["id"] + ".json"
    out = OUT / "cases" / name
    if out.exists():
        return
    arms = load(HIST / "E005-1.29" / "cases" / name)
    cache = load(HIST / "scores" / name)
    valid = arms["F01"]["valid"]
    ids = {k: arms[k]["hash"] for k in ("F01", "F02", "F03", "F04", "F12", "F13")}
    if ids["F12"] != ids["F13"]:
        raise ValueError("reviewed arms changed")
    extra = 0
    actions = {}
    for a, mode in (("F12", "pbit"), ("F13", "empty")):
        h = ids[a]
        if valid:
            obj = load(HIST / "proposal" / mode / c["dataset"] / name)
            h = value_digest(obj["model"])
            actions[a] = obj["action"]
            if h not in cache:
                cache[h] = solve_new(c, obj["model"], h)
                extra += 1
        ids[a + "pre"] = h
    # E005-1.25 uses a different initial model and seed schedule.
    old = load(
        RESULTS / "E005-1.25_local_edits" / "scores" / "rows" / c["dataset"] / name
    )
    base, edit = [
        old["records"][old["arms"][a]]["pt/repaired/17"]
        for a in ("old_anchor", "feedback")
    ]
    scores = {a: [int(cache[h][t]["hit"]) for t in TAGS] for a, h in ids.items()}
    unknown = {
        a: sum(cache[h][t].get("status") == "reference_unknown" for t in TAGS)
        for a, h in ids.items()
    }
    save(
        out,
        dict(
            scores=scores,
            ids=ids,
            valid=valid,
            actions=actions,
            old=[bool(base["valid"]), int(base["hit"]), int(edit["hit"])],
            unknown=unknown,
            new=extra,
        ),
    )


def summary(cases):
    rows = [load(OUT / "cases" / (c["id"] + ".json")) for c in cases]
    result = dict(
        n=len(rows),
        valid=sum(r["valid"] for r in rows),
        rescored=sum(r["new"] for r in rows),
        unknown=sum(sum(r["unknown"].values()) for r in rows),
    )
    for a in ("F12", "F13"):
        result[a] = dict(Counter(r["actions"][a] for r in rows if r["valid"]))
    for ok in (False, True):
        pairs = [(x, y) for r in rows for v, x, y in [r["old"]] if v == ok]
        result["old_valid_" + str(ok)] = dict(
            n=len(pairs),
            before=sum(x for x, y in pairs),
            after=sum(y for x, y in pairs),
            gained=sum(y > x for x, y in pairs),
            lost=sum(y < x for x, y in pairs),
        )
    for method, slice_ in (("pt", slice(3)), ("scip", slice(3, 4))):
        hits = {
            a: [sum(r["scores"][a][slice_]) for r in rows] for a in rows[0]["scores"]
        }
        den = 3 if method == "pt" else 1
        diffs = {}
        for a, b in (
            ("F12pre", "F13pre"),
            ("F12pre", "F12"),
            ("F13pre", "F13"),
            ("F12", "F01"),
            ("F04", "F02"),
            ("F04", "F03"),
            ("F03", "F01"),
        ):
            diffs[a + "-" + b] = dict(
                contrast(cases, [x / den for x in hits[a]], [x / den for x in hits[b]]),
                changed=sum(r["ids"][a] != r["ids"][b] for r in rows),
            )
        result[method] = dict(
            total=den * len(rows),
            hits={a: sum(v) for a, v in hits.items()},
            diffs=diffs,
        )
    return result


def main():
    with worker_lock(OUT / "run.lock"):
        if digest(HIST / "manifest.json") != MAN:
            raise ValueError("wrong manifest")
        cases = load(HIST / "cases.json")
        if len({c["id"] for c in cases}) != 990:
            raise ValueError("wrong cases")
        with ProcessPoolExecutor(max_workers=3) as pool:
            for i, _ in enumerate(pool.map(case, cases), 1):
                if i % 100 == 0:
                    print("scored", i)
        groups = {
            ds: summary([c for c in cases if c["dataset"] == ds])
            for ds in ("nlco", "dcp")
        }
        save(
            OUT / "report.json",
            dict(experiment="E005-1.31", code=version(), manifest=MAN, groups=groups),
        )
        print("COMPLETE", digest(OUT / "report.json"))


if __name__ == "__main__":
    main()
