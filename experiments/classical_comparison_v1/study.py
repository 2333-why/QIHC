"""Two crossed inputs. Store only the program for solving. Score only after sealing."""

from collections import Counter
from qihc.generic.solver_baselines.isolation import BackendPools, ensure_backend
from pathlib import Path
from importlib import metadata
import sys
import numpy as np

from experiments.blind_transfer_v1 import common as src, replay as old
from experiments.blind_transfer_v1.common import (
    BASE,
    MAN,
    digest,
    load,
    require,
    inputs,
    value_digest,
    worker_lock,
    SEEDS,
)
from experiments.blind_transfer_v1.replay import sealed
from experiments.contract_feedback_v1.projection import project
from experiments.confirm_v1.score import bits
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .algorithms import HEURISTICS, METHODS, EXACT, run

OUT = BASE / "results/E005-1.103_classical"
SOURCES = ("predicted", "provided")
EXPECTED = "82a6882d6ac1fe79f2c5f3285c369782d551327c4492825df38de1b772c16fcb"
FRESH = "847df9c51eb526a42da56ad46b8536377c2ea36d5b5b5c111206fb6bf36f9ea7"
DECISIONS = "32effe106131c5017c8bd7322507d66a0f0d83a66bf672f8559ebd815211aa06"


def code():
    root = Path(__file__).resolve().parents[2]
    files = [
        "experiments/classical_comparison_v1/" + a + ".py"
        for a in ("algorithms", "study")
    ]
    files += [
        "qihc/generic/solver_baselines/" + a + ".py"
        for a in ("milp", "cp_sat", "sampling")
    ]
    return dict(
        main=old.version(),
        files={k: digest(root / k) for k in files},
        libraries={
            k: metadata.version(k)
            for k in ("ortools", "highspy", "pyscipopt", "numpy", "scipy")
        },
    )


def setup():
    m, cs = inputs()
    require(digest(MAN) == EXPECTED, "source manifest")
    z, h = old.manifest("fresh", cs)
    require(
        h == FRESH and digest(old.archive("fresh")) == DECISIONS, "predicted source"
    )
    f = src.OUT / "references.json"
    require(digest(f) == m["references"], "gold binding")
    oracle = load(f)
    cases = []
    for c in cs:
        i = c["id"]
        p = src.pred("fresh", c)
        require(digest(p) == z["hashes"][i], "draft")
        pred, _ = project(c["question"], load(p)["value"]["model"])
        row = dict(predicted=pred, provided=oracle[i]["gold"])
        for model in row.values():
            if model is not None:
                require(
                    not model["logic"]
                    and all(
                        (v["lower"], v["upper"]) == (0, 1) for v in model["variables"]
                    ),
                    "binary scope",
                )
        cases.append(dict(id=i, programs=row))
    p = OUT / "programs.json"
    key = sealed(p, cases)
    binding = dict(
        manifest=EXPECTED, fresh=FRESH, decisions=DECISIONS, programs=key, code=code()
    )
    print("READY", len(cs), sealed(OUT / "manifest.json", binding), flush=True)


def verify():
    v = load(OUT / "manifest.json")
    p = OUT / "programs.json"
    require(
        v
        == dict(
            manifest=EXPECTED,
            fresh=FRESH,
            decisions=DECISIONS,
            programs=digest(p),
            code=code(),
        ),
        "configuration drift",
    )
    data = load(p)
    require(len(data) == len({d["id"] for d in data}) == 504, "cohort")
    return data, digest(OUT / "manifest.json")


def trials(k):
    return (17,) if k in EXACT else SEEDS


def path(cid):
    return OUT / "runs" / (cid + ".json")


def group(c, backend):
    ensure_backend(backend)
    if backend == "cp_sat":
        from ortools.sat.python import cp_model
    elif backend == "scip":
        import pyscipopt
    elif backend == "highs":
        import highspy
    i = c["id"]
    rng = np.random.default_rng(int(value_digest(i)[:8], 16))
    methods = list(HEURISTICS) if backend == "sampling" else [backend]
    order = list(SOURCES)
    rng.shuffle(methods)
    rng.shuffle(order)
    data = {s: {} for s in SOURCES}
    for s in order:
        for k in methods:
            data[s][k] = [run(c["programs"][s], i, r, k) for r in trials(k)]
    return data


def replay():
    cases, lock = verify()
    backends = ("sampling", "highs", "scip", "cp_sat")
    files = {}
    tasks = {}
    with BackendPools(backends, 6) as pools:
        for c in cases:
            i = c["id"]
            p = path(i)
            if p.exists():
                z = load(p)
                require(z["manifest"] == lock and z["id"] == i, "resume key")
                files[i] = digest(p)
                continue
            tasks[i] = [pools.submit(k, group, c, k) for k in backends]
        for i, futures in tasks.items():
            data = {s: {} for s in SOURCES}
            for f in futures:
                part = f.result()
                for s in SOURCES:
                    data[s].update(part[s])
            require(all(set(val) == set(METHODS) for val in data.values()), "methods")
            files[i] = sealed(path(i), dict(id=i, manifest=lock, outputs=data))
            if len(files) % 24 == 0:
                print("DONE", len(files), flush=True)
    files = {c["id"]: files[c["id"]] for c in cases}
    print("FROZEN", sealed(OUT / "frozen.json", dict(lock=lock, hashes=files)))


def aggregate(rows):
    out = {}
    for a in SOURCES:
        out[a] = {}
        for k in METHODS:
            vv = [r[a][k] for r in rows]
            t = [z * 1e3 for x in vv for z in x["sec"] if z is not None]
            out[a][k] = dict(
                n=len(rows),
                trials=len(rows) * len(trials(k)),
                hits=np.asarray([v["h"] for v in vv]).sum(0).tolist(),
                feasible=np.asarray([v["f"] for v in vv]).sum(0).tolist(),
                proofs=sum(sum(x["proof"]) for x in vv),
                ms=np.quantile(t, [0.25, 0.5, 0.75]).tolist() if t else None,
                status=dict(Counter(q for x in vv for q in x["status"])),
            )
    return out


def compare(rows):
    tests = {}
    for a in SOURCES:
        x = np.array([r[a]["guided"]["h"] for r in rows])
        for k in HEURISTICS:
            if k == "guided":
                continue
            d = x - np.array([r[a][k]["h"] for r in rows])
            tests[a + "." + k] = dict(
                **paired(rows, d.mean(axis=1)),
                gains=int((d > 0).sum()),
                losses=int((d < 0).sum()),
                seed_gains=d.sum(0).tolist(),
            )
    holm(list(tests.values()))
    return tests


def report():
    cases, lock = verify()
    p = OUT / "frozen.json"
    f = load(p)
    require(
        f["lock"] == lock
        and f["hashes"] == {c["id"]: digest(path(c["id"])) for c in cases},
        "decision hashes",
    )
    m, cs = inputs()
    require([c["id"] for c in cs] == [c["id"] for c in cases], "case order")
    ref = src.OUT / "references.json"
    require(
        m["references"] == digest(ref) and digest(old.archive("fresh")) == DECISIONS,
        "scoring lock",
    )
    refs = load(ref)
    orig = load(old.archive("fresh"))["hashes"]
    rows = []
    for c in cs:
        i = c["id"]
        u = load(path(i))["outputs"]
        archive = src.decision("fresh", c)
        require(digest(archive) == orig[i], "stored solver")
        require(
            [r["x"] for r in u["predicted"]["guided"]] == load(archive)["out"]["full"],
            "reproduction " + i,
        )
        v = dict(id=i, dataset=c["dataset"], family=c["family"])
        for a in SOURCES:
            v[a] = {}
            for k in METHODS:
                trials0 = u[a][k]
                require(len(trials0) == len(trials(k)), "attempt count")
                flags = [bits(refs[i], e["x"]) for e in trials0]
                if a == "provided":
                    require(
                        all(
                            not e["proof"] or t[0]
                            for t, e in zip(flags, trials0, strict=True)
                        ),
                        "false certificate",
                    )
                v[a][k] = dict(
                    h=[z[0] for z in flags],
                    f=[z[1] for z in flags],
                    sec=[e["seconds"] for e in trials0],
                    status=[e["status"] for e in trials0],
                    proof=[int(e["proof"]) for e in trials0],
                )
        rows.append(v)
    counts = {}
    for ds, n in src.COUNT.items():
        part = [r for r in rows if r["dataset"] == ds]
        require(len(part) == n, "size")
        counts[ds] = aggregate(part)
        for g in sorted({r["family"] for r in part}):
            counts[ds + "." + g] = aggregate([r for r in part if r["family"] == g])
    tests = compare([r for r in rows if r["dataset"] == "novel"])
    ips = sealed(OUT / "rows.json", rows)
    print(
        "REPORT",
        sealed(
            OUT / "report.json",
            dict(lock=lock, inputs=digest(p), rows=ips, counts=counts, tests=tests),
        ),
    )
    for a, q in counts["novel"].items():
        print(a, [(k, sum(r["hits"]), r["trials"]) for k, r in q.items()])


if __name__ == "__main__":
    with worker_lock(OUT / "experiments.lock"):
        for act in sys.argv[1:]:
            {"prepare": setup, "replay": replay, "report": report}[act]()
