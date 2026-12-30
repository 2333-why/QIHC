"""Separate blind fixed-chain readout from exact evaluation on the unseen panel."""

from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

from qihc.experiment_runtime.storage import save
from . import design as d
from .decode import config
from .design import (
    OUT,
    LOCK,
    WRITERS,
    TESTS,
    SEEDS,
    digest,
    value_digest,
    require,
    worker_lock,
    load,
    sealed,
    inputs,
    frozen,
    reach,
)

TRACK = OUT / "tracks"
FROZEN = TRACK / "frozen.json"
MEASURES = ("valid", "exact", "raw", "late", "explicit", "orders", "faces", "native")


def contract(c, m):
    """Check the one domain on which this fixed-block contrast is defined."""
    if not m:
        return None, None, "parse"
    if len(m["variables"]) != len(c["variable_names"]) or any(
        (v["name"], v["lower"], v["upper"]) != (f"x{i}", 0, 1)
        for i, v in enumerate(m["variables"])
    ):
        return None, None, "variables"
    if m["logic"] or m["constraints"]:
        return None, None, "constraints"
    if reach.engine.block(m) is None:
        return None, None, "dense"
    y, kind = reach.old.project(c["question"], m)
    require(
        kind in ("sym", "none") and reach.engine.block(y) is not None, "block policy"
    )
    return m, y, kind


def sources(cs):
    # Either both prediction sets have sealed, verified indexes or no replay can begin.
    meta = {tag: frozen.manifest(OUT / tag, config(tag), cs) for tag in WRITERS}
    root = dict(
        inputs=digest(LOCK),
        sources={tag: v[1]["predictions"] for tag, v in meta.items()},
    )
    jobs = []
    for tag in WRITERS:
        for c in cs:
            q = c["id"]
            h = meta[tag][0][q]
            jobs.append(
                (tag, c, dict(writer=tag, id=q, prediction=h, inputs=root["inputs"]))
            )
    return jobs, root


def read_model(job):
    tag, c, b = job
    p = frozen.prediction(OUT / tag, c)
    require(digest(p) == b["prediction"], "prediction digest")
    x = load(p)
    require(
        x["case_id"] == c["id"] and x["settings"] == config(tag), "prediction identity"
    )
    m, y, kind = contract(c, x["value"]["model"])
    info = dict(
        prompt=x["prompt_tokens"],
        completion=x["completion_tokens"],
        parsed=int(x["value"]["model"] is not None),
        kind=kind,
    )
    return m, y, info


def filename(job):
    return TRACK / job[0] / (job[1]["id"] + ".json")


def load_runs(job):
    return reach.f.read(filename(job), job[2])


def replay_one(job):
    m, y, info = read_model(job)
    f = filename(job)
    if f.is_file():
        a = load_runs(job)
        require(a["info"] == info and len(a["trials"]) == len(SEEDS), "cache")
    else:
        trials = [reach.f.run_one(m, y, job[1]["graph"], s) for s in SEEDS]
        data = dict(info=info, trials=trials)
        save(f, dict(binding=job[2], data=data, hash=value_digest(data)))
    return digest(f)


def replay():
    _, cs = inputs()
    jobs, root = sources(cs)
    hashes = {tag: {} for tag in WRITERS}
    with ProcessPoolExecutor(3) as pool:
        for job, h in zip(jobs, pool.map(replay_one, jobs), strict=True):
            tag, c, _ = job
            hashes[tag][c["id"]] = h
            if len(hashes[tag]) % 12 == 0:
                print("REPLAY", tag, len(hashes[tag]), flush=True)
    print("SEALED", sealed(FROZEN, dict(root, hashes=hashes)))


def cut(x, edges):
    return sum(((x >> i) ^ (x >> j)) & 1 for i, j in edges)


def optima(c, ref, g):
    goals = d.enumerate_sets.enumerate_set(c, ref)
    expected = sum(int(b) << j for j, b in enumerate(ref["x"]))
    full = (1 << g["n"]) - 1
    goal_set = set(goals)
    require(expected in goal_set and len(goals) == len(goal_set), "reference masks")
    require(
        all(
            0 <= v <= full
            and v ^ full in goal_set
            and cut(v, g["edges"]) == ref["optimum"]
            for v in goals
        ),
        "cut values",
    )
    return goals


def score_one(task):
    job, h, g, ref, masks = task
    tag, c, _ = job
    require(digest(filename(job)) == h, "frozen track")
    series = load_runs(job)
    m, y, info = read_model(job)
    require(info == series["info"], "metadata")
    exact = int(reach.canonical(y) == reach.canonical(ref["gold"]))
    draft = int(reach.canonical(m) == reach.canonical(ref["gold"]))
    goals = np.asarray(masks, dtype=np.uint32)
    rows = []
    for s, a in zip(SEEDS, series["trials"], strict=True):
        r = reach.evidence(m, y, c["graph"], s, a, goals, exact)
        scores = {}
        answers = {}
        for key, arm in (("raw", "raw"), ("late", "late"), ("native", "native")):
            ans = a["prefix"].get(arm)
            v = None if ans is None else cut(ans, g["edges"])
            require(
                int(v == ref["optimum"]) == r[key]
                and (v is None or v <= ref["optimum"]),
                "decision",
            )
            scores[key] = v
            answers[key] = ans
        require(r["answer"] == answers["native"], "record identity")
        rows.append(dict(seed=s, scores=scores, answers=answers, **r))
    return dict(
        writer=tag,
        graph=c["graph"],
        id=c["id"],
        info=info,
        exact=exact,
        draft=draft,
        trials=rows,
    )


def summarize(groups):
    stacks = {}
    totals = {}
    for tag in WRITERS:
        items = groups[tag]
        require(len(items) == d.N and len({x["graph"] for x in items}) == d.N, "graphs")
        for a in items:
            require(
                a["writer"] == tag
                and [v["seed"] for v in a["trials"]] == list(SEEDS)
                and all(v["exact"] == a["exact"] for v in a["trials"]),
                "seeds",
            )

        def stack(k):
            return np.array([[row[k] for row in a["trials"]] for a in items])

        z = stacks[tag] = {k: stack(k) for k in MEASURES}
        require(
            np.all(z["native"] <= z["faces"])
            and np.all(z["explicit"] <= z["orders"])
            and np.all(z["orders"] <= z["faces"])
            and np.all(z["faces"] <= z["valid"]),
            "inclusion",
        )
        summary = {
            k: sum(a["info"][k] for a in items)
            for k in ("parsed", "prompt", "completion")
        }
        totals[tag] = dict(
            **summary,
            draft=sum(a["draft"] for a in items),
            restored=sum(a["exact"] for a in items),
            usable=int(z["valid"][:, 0].sum()),
            hits={k: int(z[k].sum()) for k in MEASURES},
        )
    fresh, sft = stacks["fresh"], stacks["sft"]
    graphs = [dict(id=c["graph"]) for c in groups["fresh"]]
    require(graphs == [dict(id=c["graph"]) for c in groups["sft"]], "matched writers")
    contrasts = [
        fresh["native"] - fresh["orders"],
        fresh["exact"][:, :1] - sft["exact"][:, :1],
        fresh["native"] - sft["native"],
    ]
    tests = {}
    for label, z in zip(TESTS, contrasts, strict=True):
        tests[label] = dict(
            wins=int((z > 0).sum()),
            losses=int((z < 0).sum()),
            **reach.paired(graphs, z.mean(axis=1)),
        )
    reach.holm(list(tests.values()))
    return dict(totals=totals, tests=tests)


def score():
    h, cs = inputs()
    jobs, root = sources(cs)
    lock = load(FROZEN)
    require(all(lock[k] == v for k, v in root.items()), "prediction locks")
    require(digest(OUT / "references.json") == h["refs"], "reference digest")
    refs = load(OUT / "references.json")
    gs = load(OUT / "graphs.json")
    targets = {c["id"]: optima(c, refs[c["id"]], gs[c["graph"]]) for c in cs}
    tasks = []
    for job in jobs:
        tag, c, _ = job
        i = c["id"]
        tasks.append((job, lock["hashes"][tag][i], gs[c["graph"]], refs[i], targets[i]))
    rows = {tag: [] for tag in WRITERS}
    with ProcessPoolExecutor(3) as pool:
        for a in pool.map(score_one, tasks):
            rows[a["writer"]].append(a)
            if len(rows[a["writer"]]) % 12 == 0:
                print("SCORE", a["writer"], len(rows[a["writer"]]), flush=True)
    report = dict(
        panel=digest(LOCK),
        tracks=digest(FROZEN),
        optima=sealed(OUT / "optima.json", targets),
        rows=sealed(OUT / "rows.json", rows),
        **summarize(rows),
    )
    print(
        "REPORT", sealed(OUT / "report.json", report), report["totals"], report["tests"]
    )


def status():
    for tag in WRITERS:
        p = OUT / tag / "predictions"
        print(
            tag,
            "predictions",
            len(list(p.glob("nv*.json"))),
            "sealed",
            (p / "frozen.json").is_file(),
            "tracks",
            len(list((TRACK / tag).glob("nv*.json"))),
        )
    print("sealed", FROZEN.is_file(), "reported", (OUT / "report.json").is_file())


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "status":
        status()
    else:
        with worker_lock(OUT / "run.lock"):
            {"replay": replay, "score": score}[command]()
