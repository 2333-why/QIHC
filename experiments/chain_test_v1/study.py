"""Blind replay, then a separate original-question audit. Run pack first on the server."""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from qihc.experiment_runtime.storage import save
from experiments.contract_feedback_v1.report import canonical
from experiments.paper_evidence_v1 import cut_replay as independent
from experiments.paper_evidence_v1.feedback import corrected
from . import pack
from .design import (
    OUT,
    LOCK,
    N,
    WRITERS,
    SEEDS,
    TESTS,
    CELLS,
    PER_CELL,
    require,
    digest,
    load,
    panel,
    study,
    prev,
    sealed,
    value_digest,
    worker_lock,
)
from .references import MAN

reach = prev.reach
f = reach.f
TAGS = (*WRITERS, "compiler")
END = ("raw", "late", "native", "full", "local", "sample")
PREFIX = ("raw", "late", "native", "full")
ORACLE = ("explicit", "orders", "faces")
TRACKS = OUT / "tracks"
SEAL = TRACKS / "frozen.json"
REPORT = OUT / "report.json"


def version():
    return value_digest(
        dict(
            runner=digest(Path(__file__)),
            pack=digest(Path(pack.__file__)),
            source=prev.version(),
            panel=MAN,
            seeds=list(SEEDS),
            tags=list(TAGS),
            numpy=np.__version__,
            python=list(sys.version_info[:3]),
        )
    )


def compiler(c):
    lines = c["question"].splitlines()
    (data,) = (json.loads(s) for s in lines if s.startswith("{"))
    # Given the task identity, a solver can read every edge without a writer.
    return panel.cohort.graph_model(
        "MAXCUT", len(c["variable_names"]), dict(pairs=data["undirected edges"])
    )


def models(c, predictions):
    for tag in TAGS:
        if tag == "compiler":
            model, n_in, n_out = compiler(c), 0, 0
        else:
            row = predictions[tag]
            model = row["value"]["model"]
            parsed = prev.infer.parse(c, row["value"]["raw"])["model"]
            require(parsed == model, "reparse")
            n_in, n_out = row["prompt_tokens"], row["completion_tokens"]
        m, y, why = study.contract(c, model)
        if m is not None:
            kind, projection = corrected(c["question"], canonical(m))
            require(
                kind == why and projection == canonical(y), "independent projection"
            )
        yield tag, m, y, dict(
            kind=why,
            parsed=int(model is not None),
            usable=int(m is not None),
            prompt=n_in,
            completion=n_out,
        )


def mask(x):
    return int(reach.observe.encode([x])[0])


def trial(m, y, graph, seed, common):
    if m is None:
        return dict(
            seed=seed,
            end={k: None for k in END},
            prefix={k: None for k in PREFIX},
            paid={},
        )
    r = f.run_one(m, y, graph, seed)
    k = (value_digest(y), seed)
    if k not in common:
        sample, local, _ = reach.engine.policy(y, graph, seed, False)
        common[k] = dict(sample=mask(sample), local=mask(local), full=r["end"]["full"])
    require(common[k]["full"] == r["end"]["full"], "shared projected program")
    a = dict(
        seed=seed,
        end={**{j: r["end"][j] for j in END[:4]}, **common[k]},
        prefix={j: r["prefix"][j] for j in PREFIX},
        paid={j: r["paid"][j] for j in ("raw", "native", "full")},
    )
    if m == y:
        require(len(set(a["end"][j] for j in END[:4])) == 1, "no-op feedback")
    return a


def file(g):
    return TRACKS / (g + ".json")


def solve_one(job):
    c, predictions, binding = job
    g = c["graph"]
    path = file(g)
    if path.exists():
        cached = f.read(path, binding)
        require(
            tuple(cached) == TAGS
            and all(
                [r["seed"] for r in a["trials"]] == list(SEEDS) for a in cached.values()
            ),
            "cached seed set",
        )
    else:
        data = {}
        common, same = {}, {}
        for tag, m, y, info in models(c, predictions):
            key = value_digest((m, y))
            if key not in same:
                same[key] = [trial(m, y, g, s, common) for s in SEEDS]
            data[tag] = dict(info=info, trials=same[key])
        save(path, dict(binding=binding, data=data, hash=value_digest(data)))
    return g, digest(path)


def source():
    require(digest(LOCK) == MAN, "manifest")
    cases, graphs, data = pack.local()
    cfg = dict(version=version(), lock=MAN, sources=digest(pack.BIND))
    jobs = []
    for c in cases:
        k = c["id"]
        p = {tag: data[tag][k] for tag in WRITERS}
        jobs.append((c, p, dict(cfg, graph=c["graph"], input=value_digest(p))))
    return jobs, graphs, cfg


def replay(workers):
    jobs, _, cfg = source()
    hashes = {}
    with ProcessPoolExecutor(workers) as pool:
        for g, h in pool.map(solve_one, jobs):
            require(g not in hashes, "duplicate track")
            hashes[g] = h
            if len(hashes) % 12 == 0:
                print("REPLAY", len(hashes), flush=True)
    require(len(hashes) == N, "all tracks")
    print("SEALED", sealed(SEAL, dict(cfg, tracks=hashes)))


def score_trial(a, m, y, g, gid, goals, opt, exact):
    seed = a["seed"]
    if m is None:
        require(
            not a["paid"]
            and all(v is None for v in (*a["end"].values(), *a["prefix"].values())),
            "invalid draft must abstain",
        )
        r = dict.fromkeys(ORACLE, 0)
        witness = None
        signatures = None
    else:
        record, signatures, history, completions = independent.trajectory(
            gid, seed, [canonical(m), canonical(y)]
        )
        require(record == {k: a["prefix"][k] for k in record}, "fixed-chain endpoint")
        for k, arm in zip(
            ("paid_before", "paid_after"), ("raw", "native"), strict=True
        ):
            codes = f.t.unpack(a["paid"][arm])[:1792]
            require(
                hashlib.sha256(codes.astype("<u4").tobytes()).hexdigest()
                == signatures[k],
                "trajectory digest",
            )
        r, witness = independent.oracle(goals, history, completions, record["native"])
        # Reconstruct the pre-repair oracle independently from the original runtime.
        audit = reach.evidence(
            m, y, gid, seed, a, np.asarray(goals, dtype=np.uint32), exact
        )
        require(
            r == {k: audit[k] for k in ORACLE} and witness == audit["witness"],
            "oracle audit",
        )
        for k in ("raw", "full", "native"):
            require(a["end"][k] in f.t.unpack(a["paid"][k]), "unpaid answer")
        require(a["end"]["late"] in f.t.unpack(a["paid"]["raw"]), "late pool")
    answers = {**a["end"], **{"pre_" + k: v for k, v in a["prefix"].items()}}
    hits, scores = {}, {}
    for k, x in answers.items():
        v = None
        if x is not None:
            require(isinstance(x, int) and 0 <= x < (1 << g["n"]), "encoded cut")
            v = study.cut(x, g["edges"])
            require(v <= opt and ((v == opt) == (x in goals)), "original objective")
        hits[k] = int(v == opt)
        scores[k] = v
    require(
        hits["pre_raw"] <= r["explicit"] <= r["orders"] <= r["faces"]
        and hits["pre_native"] <= r["faces"],
        "nested candidates",
    )
    if exact:
        require(hits["pre_native"] == r["faces"], "exact conditional completion")
    require((witness is not None) == (hits["pre_native"] > r["orders"]), "witness")
    return dict(
        seed=seed,
        answers=answers,
        scores=scores,
        hits=dict(**hits, **r),
        witness=witness,
        signatures=signatures,
    )


def grade_one(args):
    job, h, g, ref, goals = args
    c, predictions, binding = job
    gid = c["graph"]
    path = file(gid)
    require(digest(path) == h, "track digest")
    rows = f.read(path, binding)
    target = canonical(ref["gold"])
    require(
        compiler(c) == ref["gold"] and goals == study.optima(c, ref, g),
        "reference validation",
    )
    data = {}
    for tag, m, y, info in models(c, predictions):
        part = rows[tag]
        require(
            info == part["info"] and [a["seed"] for a in part["trials"]] == list(SEEDS),
            "track scope",
        )
        draft = int(canonical(m) == target)
        exact = int(canonical(y) == target)
        tags = info.copy()
        pairs = target[3]
        predicted = canonical(m)[3] if m is not None else []
        tags.update(
            draft=draft,
            exact=exact,
            support=int([e[:2] for e in predicted] == [e[:2] for e in pairs]),
            interactions=int(
                m is not None and canonical(m)[1] == "max" and predicted == pairs
            ),
            reversed=int(
                m is not None
                and canonical(m)[1] == "max"
                and predicted == [[u, v, -q] for u, v, q in pairs]
            ),
        )
        z = [
            score_trial(a, m, y, g, gid, goals, ref["optimum"], exact)
            for a in part["trials"]
        ]
        data[tag] = dict(info=tags, trials=z)
    for tag in WRITERS:
        if data[tag]["info"]["exact"]:
            for a, b in zip(
                data[tag]["trials"], data["compiler"]["trials"], strict=True
            ):
                for k in ("full", "local", "sample", "pre_full"):
                    require(
                        a["answers"][k] == b["answers"][k], "exact program, same seed"
                    )
    return dict(
        id=gid,
        n=g["n"],
        density=g["density"],
        wording=g["wording"],
        optimum=int(ref["optimum"]),
        nopt=len(goals),
        data=data,
    )


def tests(units, contrasts, rounds=10000):
    # All entries are integer counts per graph. Keep every graph within its design cell.
    groups = [
        [i for i, x in enumerate(units) if x == cell] for cell in sorted(set(units))
    ]
    require(groups and all(len(g) == len(groups[0]) for g in groups), "balanced cells")
    ix = np.asarray(groups)
    rng = np.random.default_rng(143)
    totals = np.stack([x.sum(axis=1) for x in contrasts], axis=1)
    limits = np.array([len(units) * x.shape[1] for x in contrasts])
    observed = totals.sum(0)
    require(len(observed) == len(TESTS), "test family")
    boot = np.empty((rounds, len(TESTS)))
    extreme = np.zeros(len(TESTS), dtype=int)
    for start in range(0, rounds, 200):
        stop = min(start + 200, rounds)
        pick = rng.integers(0, ix.shape[1], (stop - start, *ix.shape))
        resample = ix[np.arange(ix.shape[0])[:, None], pick]
        boot[start:stop] = totals[resample].sum(axis=(1, 2)) * 100 / limits
    for start in range(0, rounds, 200):
        s = rng.integers(0, 2, (min(rounds - start, 200), len(units))) * 2 - 1
        extreme += (np.abs(s @ totals) >= np.abs(observed)).sum(0)
    result = {}
    for j, (key, z) in enumerate(zip(TESTS, contrasts, strict=True)):
        result[key] = dict(
            delta=float(100 * observed[j] / limits[j]),
            ci=np.quantile(boot[:, j], [0.025, 0.975]).tolist(),
            n=int(limits[j]),
            wins=int((z > 0).sum()),
            losses=int((z < 0).sum()),
            graphs_won=int((totals[:, j] > 0).sum()),
            graphs_lost=int((totals[:, j] < 0).sum()),
            p=float((extreme[j] + 1) / (rounds + 1)),
        )
    reach.holm(list(result.values()))
    return result


def summarize(rows):
    cells = [(r["n"], r["density"], r["wording"]) for r in rows]
    require(
        len({r["id"] for r in rows}) == len(rows) == N
        and all(cells.count(c) == PER_CELL for c in CELLS),
        "all graphs",
    )
    by_tag, arrays = {}, {}
    for tag in TAGS:
        vals = [r["data"][tag] for r in rows]
        for v in vals:
            require(
                [t["seed"] for t in v["trials"]] == list(SEEDS), "all repeated seeds"
            )
        info = {
            k: sum(v["info"][k] for v in vals) for k in vals[0]["info"] if k != "kind"
        }
        a = {
            k: np.array([[t["hits"][k] for t in v["trials"]] for v in vals])
            for k in vals[0]["trials"][0]["hits"]
        }
        a["exact"] = np.array([[v["info"]["exact"]] for v in vals])
        arrays[tag] = a
        by_tag[tag] = dict(details=info, totals={k: int(x.sum()) for k, x in a.items()})
    b, s = arrays["fresh"], arrays["sft"]
    contrasts = [
        b["exact"] - s["exact"],
        b["full"] - s["full"],
        b["full"] - arrays["replay"]["full"],
        b["full"] - arrays["equal"]["full"],
        b["full"] - b["raw"],
        b["full"] - b["local"],
        b["full"] - b["sample"],
        b["pre_native"] - b["orders"],
    ]
    return dict(n=N, seeds=len(SEEDS), totals=by_tag, tests=tests(cells, contrasts))


def score(workers):
    jobs, graphs, cfg = source()
    lock = load(SEAL)
    require(
        lock["binding"] == cfg and set(graphs) == set(lock["tracks"]), "replay manifest"
    )
    for g, h in lock["tracks"].items():
        require(digest(file(g)) == h, "frozen decisions")
    refs = {}
    for name in ("references", "optima"):
        p = OUT / (name + ".json")
        require(digest(p) == load(LOCK)[name], "reference digest")
        refs[name] = load(p)
    params = []
    for job in jobs:
        gid = job[0]["graph"]
        k = job[0]["id"]
        params.append(
            (
                job,
                lock["tracks"][gid],
                graphs[gid],
                refs["references"][k],
                refs["optima"][k],
            )
        )
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(grade_one, params):
            rows.append(r)
            if len(rows) % 24 == 0:
                print("SCORE", len(rows), flush=True)
    report = dict(
        binding=cfg,
        freeze=digest(SEAL),
        rows=sealed(OUT / "rows.json", rows),
        **summarize(rows),
    )
    print("REPORT", sealed(REPORT, report), report["tests"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["pack", "replay", "score", "export"])
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    require(1 <= args.workers <= 16, "worker cap")
    with worker_lock(OUT / "stage.lock"):
        if args.action == "pack":
            pack.pack()
        elif args.action == "export":
            from .export import export

            export()
        else:
            {"replay": replay, "score": score}[args.action](args.workers)
