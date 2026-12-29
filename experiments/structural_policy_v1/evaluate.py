"""Paired capacity control. Select by the program only, before scoring."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from experiments.binary_language_v1 import frozen
from experiments.blind_training_v1 import data as student
from experiments.llama_training_v1 import data as llama
from experiments.blind_transfer_v1 import common as old, replay as source
from experiments.capacity_readout_v1 import capacity
from experiments.priced_readout_v1 import price, dataset as priced
from experiments.classical_comparison_v1 import (
    algorithms as comparison,
    study as classic,
)
from experiments.contract_feedback_v1.projection import project
from experiments.confirm_v1.score import bits
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .cohort import (
    OUT,
    DATA,
    MAN,
    EXPECTED,
    SEEDS,
    load,
    require,
    worker_lock,
    panel,
    code,
    sealed,
    digest,
    value_digest,
)
from .infer import config, TEST

TRAIN = ("17", "29", "43")
REP = {
    "fresh": ("fresh",),
    "student": TRAIN,
    "llama": ("llama",),
    "q32": ("q32",),
    "q4": ("q4",),
}
CONTROL = ("guided", "ga", "tabu", "ga_same", "tabu_same")
METHODS = ("structural", *CONTROL, "perturb", "best")


def folder(t):
    if t in TRAIN:
        p = student.run(int(t))
        return p / "predictions" / "guided", p / "decisions" / "guided"
    elif t == "fresh":
        return old.output(t), old.OUT / "decisions" / t
    elif t == "llama":
        p = llama.folder("guided")
    else:
        require(t in TEST, "source")
        p = OUT / t
    return p / "predictions", p / "decisions"


def snapshot(t, cs):
    pre, dec = folder(t)
    f = pre / "frozen.json"
    key = dict(pred=digest(f))
    hashes = load(f)["hashes"]
    ids = {c["id"] for c in cs}
    require(set(hashes) == ids, "prediction coverage")
    prior = {}
    if t in TEST:
        require(
            frozen.manifest(pre.parent, config(t), cs)[0] == hashes,
            "panel configuration",
        )
    else:
        d = dec / "frozen.json"
        key["original"] = digest(d)
        prior = load(d)["hashes"]
        require(set(prior) == ids, "original coverage")
        if t == "fresh":
            require(
                key["pred"] == classic.FRESH and key["original"] == classic.DECISIONS,
                "fresh",
            )
        elif t in TRAIN:
            r = student.run(int(t)) / "reports/guided.json"
            require(
                digest(r) == load(student.OUT / "summary.json")["inputs"][t + ".guided"]
                and load(r)["decisions"] == digest(d),
                "student",
            )
        else:
            require(
                load(llama.folder("guided") / "report.json")["source"] == digest(d),
                "llama",
            )
    return key, hashes, prior


def tasks(tag):
    targets = REP[tag]
    locked = tag in TEST
    cs = panel() if locked else old.inputs()[1]
    require(digest(old.MAN) == EXPECTED, "old panel")
    info = dict(
        tag=tag,
        source=digest(MAN) if locked else EXPECTED,
        versions=code("evaluate"),
        seeds=list(SEEDS),
        solver=source.version(),
        controls=[digest(Path(m.__file__)) for m in (comparison, price, capacity)],
    )
    jobs = []
    cache = {}
    if tag == "fresh":
        a = classic.OUT / "frozen.json"
        b = priced.OUT / "generated/frozen.json"
        require(
            digest(a)
            == "ee0813ada730fcd5b2189963dd6d6813276f8bfc13899c28f8b6455df6dd14bd"
            and digest(b) == load(b.parent / "report.json")["source"],
            "existing comparisons",
        )
        k, l = load(a)["hashes"], load(b)["hashes"]
        cache = {c["id"]: [k[c["id"]], l[c["id"]]] for c in cs}
        info["reuse"] = [digest(a), digest(b)]
    info["writers"] = {}
    for t in targets:
        key, h, d = snapshot(t, cs)
        info["writers"][t] = key
        for c in cs:
            i = c["id"]
            jobs.append((tag, t, c, h[i], d.get(i), cache.get(i)))
    return cs, info, jobs


def path(tag, t, i):
    return OUT / tag / "runs" / t / (i + ".json")


def reuse(i, hashes):
    a = classic.path(i)
    b = priced.OUT / "generated/choices" / (i + ".json")
    require([digest(a), digest(b)] == hashes, "frozen comparison")
    out = load(a)["outputs"]["predicted"]
    return out, load(b)["rows"]


def policy(m, i, backup=None, cache=None):
    if cache:
        saved, dense = reuse(i, cache)
    else:
        saved, dense = {}, []
    res = {k: [] for k in METHODS}
    selected = bool(capacity.applies(m))
    for j, s in enumerate(SEEDS):

        def baseline(k):
            if k in saved:
                return saved[k][j]["x"]
            if k == "guided" and backup is not None:
                return backup[j]
            return comparison.run(m, i, s, k)["x"]

        main = baseline("guided")
        if backup is not None:
            require(main == backup[j], "guided archive")
        z = dense[j] if dense else price.solve(m, i, s, main)
        require(z["selected"] == selected, "gate")
        answers = z["solutions"]
        item = answers["priced"]
        require(selected or item == main, "pass through")
        res["structural"].append(item)
        res["guided"].append(main)
        for k in ("ga", "tabu"):
            x = baseline(k)
            res[k].append(x)
            res[k + "_same"].append(item if selected else x)
        for k in ("perturb", "best"):
            res[k].append(answers[k])
    return dict(selected=selected, answers=res)


def solve(a):
    args, h = a
    tag, t, c, p_sha, d_sha, cache = args
    i = c["id"]
    f = path(tag, t, i)
    if f.exists():
        x = load(f)
        require(x["lock"] == h and x["id"] == i, "stale")
        return digest(f)
    pred, dec = folder(t)
    p = pred / (i + ".json")
    require(digest(p) == p_sha, "draft")
    r = load(p)
    require(r["case_id"] == i, "case")
    m, _ = project(c["question"], r["value"]["model"])
    backup = None
    if d_sha:
        d = dec / (i + ".json")
        require(digest(d) == d_sha, "original")
        z = load(d)
        require(
            z["model"] == value_digest(m) and z["prediction"] == p_sha, "model hash"
        )
        backup = z["out"]["full"]
    result = policy(m, i, backup, cache)
    return sealed(f, dict(lock=h, id=i, valid=m is not None, **result))


def replay(tag):
    _, info, jobs = tasks(tag)
    h = value_digest(info)
    files = {}
    with ProcessPoolExecutor(6) as p:
        for args, v in zip(
            jobs, p.map(solve, [(j, h) for j in jobs], chunksize=3), strict=True
        ):
            files[args[1] + "/" + args[2]["id"]] = v
            if len(files) % 72 == 0:
                print("DONE", tag, len(files), flush=True)
    print(
        "FROZEN", tag, sealed(OUT / tag / "frozen.json", dict(config=info, files=files))
    )


def summarize(rows, tests):
    def matrix(k, arm):
        return np.asarray([r[k][arm] for r in rows], int)

    a = matrix("hits", "structural")
    results = dict(
        n=len(rows),
        trials=a.size,
        programs=sum(len(r["selected"]) for r in rows),
        selected=sum(sum(r["selected"]) for r in rows),
        valid=sum(sum(r["valid"]) for r in rows),
    )
    for k in ("hits", "feasible"):
        results[k] = {arm: matrix(k, arm).sum(0).tolist() for arm in METHODS}
    if tests:
        family = {}
        for arm in CONTROL:
            b = matrix("hits", arm)
            z = a - b
            family[arm] = dict(
                **paired(rows, z.mean(1)),
                gains=int((z > 0).sum()),
                losses=int((z < 0).sum()),
                by_seed=z.sum(0).tolist(),
            )
        holm(list(family.values()))
        results["tests"] = family
    return results


def report(tag):
    cs, info, jobs = tasks(tag)
    p = OUT / tag / "frozen.json"
    z = load(p)
    require(
        z["config"] == info
        and z["files"]
        == {t + "/" + c["id"]: digest(path(tag, t, c["id"])) for _, t, c, *_ in jobs},
        "frozen",
    )
    loc = DATA if tag in TEST else old.OUT
    require(
        digest(loc / "references.json") == load(loc / "manifest.json")["references"],
        "scoring",
    )
    refs = load(loc / "references.json")
    rows = []
    for c in cs:
        i = c["id"]
        recs = [load(path(tag, t, i)) for t in REP[tag]]
        values = {}
        for a in METHODS:
            q = [bits(refs[i], x) for r in recs for x in r["answers"][a]]
            require(len(q) == 3 * len(recs), "fixed trials")
            values[a] = q
        rows.append(
            dict(
                id=i,
                group=c["dataset"],
                family=c["family"],
                n=len(c["variable_names"]),
                selected=[int(r["selected"]) for r in recs],
                valid=[int(r["valid"]) for r in recs],
                hits={a: [x[0] for x in v] for a, v in values.items()},
                feasible={a: [x[1] for x in v] for a, v in values.items()},
            )
        )
    groups = {}
    for ds in sorted({r["group"] for r in rows}):
        u = [r for r in rows if r["group"] == ds]
        groups[ds] = summarize(u, ds == "novel")
        for t in sorted({r["family"] for r in u}):
            groups[ds + "." + t] = summarize([r for r in u if r["family"] == t], False)
    a = groups["novel"]
    if tag == "fresh":
        require(
            [sum(a["hits"][k]) for k in ("guided", "ga", "tabu", "structural")]
            == [1056, 1041, 1038, 1193],
            "matched old results",
        )
    if tag == "student":
        require(sum(a["hits"]["guided"]) == 2446, "student")
    h = sealed(OUT / tag / "rows.json", rows)
    print(
        "REPORT",
        tag,
        sealed(
            OUT / tag / "report.json", dict(source=digest(p), rows=h, groups=groups)
        ),
    )
    print("COUNTS", tag, [(k, sum(v)) for k, v in a["hits"].items()])


if __name__ == "__main__":
    op = sys.argv[1]
    for tag in sys.argv[2:]:
        require(tag in REP, "tag")
        folder0 = OUT / tag
        if op == "status":
            print(
                tag,
                len(list((folder0 / "predictions").glob("n*.json"))),
                len(list((folder0 / "runs").glob("*/*.json"))),
                (folder0 / "report.json").is_file(),
            )
        else:
            with worker_lock(folder0 / "study.lock"):
                {"replay": replay, "report": report}[op](tag)
