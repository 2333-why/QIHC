"""Compare coefficients and constraint multisets on the locked primary panel."""

from collections import Counter, defaultdict
from pathlib import Path

from experiments.blind_transfer_v1.report import canonical, project
from .study import OUT, digest, inputs, load, parent, previous, require, sealed, worker_lock

PRIMARY = "fb9ce9258bb0464b8de730595d0dcdb9f50ea5c09d5c3ef4b891b60ba2651ad2"


def describe(model, target):
    if model is None:
        return dict(parsed=0, exact=0)
    full, ref = canonical(model), canonical(target)
    require(full[0] == ref[0] and full[5] == ref[5], "domains or logic")
    def constraints(x):
        return Counter((tuple(coef), op, rhs) for coef, op, rhs in x[4])
    a, b = constraints(full), constraints(ref)
    return dict(parsed=1, exact=int(full == ref), objective=int(full[1:4] == ref[1:4]),
                rows=int(a == b), missing=int(bool(b-a)), extra=int(bool(a-b)),
                missing_terms=sum((b-a).values()), extra_terms=sum((a-b).values()))


def checked(path, key):
    require(digest(path) == key, f"changed {path.name}")
    return load(path)


def run():
    summary = checked(OUT / "a.json", PRIMARY)
    root, questions, _ = inputs("a")
    compact = checked(root / "report.json", summary["sources"]["a"])
    oracle = checked(parent.OUT / "references.json", compact["references"])
    sources = dict(general=parent.OUT / "predictions/base", compact=root / "predictions")
    hashes = {k: digest(p / "frozen.json") for k, p in sources.items()}
    require(hashes["compact"] == compact["predictions"], "compact inputs")
    reports = dict(general=previous.read("base"),
                   compact={r["id"]: r for r in compact["rows"]})
    output = {}
    details = []
    for form, folder in sources.items():
        lock = load(folder / "frozen.json")["hashes"]
        counts = defaultdict(lambda: defaultdict(Counter))
        for case in questions:
            i, f = case["id"], case["family"]
            pred = checked(folder / (i + ".json"), lock[i])
            r = reports[form][i]
            require(r["family"] == f and pred["case_id"] == i, "mismatched ID")
            before = pred["value"]["model"]
            after, kind = project(case["question"], before)
            require(kind == r["kind"], "feedback")
            for tag, est in (("raw", before), ("post", after)):
                desc = describe(est, oracle[i]["gold"])
                require(desc["exact"] == r[tag + "_match"] and
                        desc["parsed"] == r["valid"], "score")
                counts[f][tag].update(desc)
                counts[f][tag]["n"] += 1
                details.append(dict(form=form, id=i, family=f, stage=tag, **desc))
        require(len(counts) == 6 and all(c["post"]["n"] == 24 for c in counts.values()),
                "strata")
        output[form] = {k: {t: dict(c) for t, c in v.items()} for k, v in counts.items()}
    m = dict(primary=PRIMARY, manifests=hashes, code=digest(Path(__file__)),
             rows=sealed(OUT / "diagnostic-rows.json", details), results=output)
    print(sealed(OUT / "diagnostic.json", m))


if __name__ == "__main__":
    with worker_lock(OUT / "diagnostic.lock"):
        run()
