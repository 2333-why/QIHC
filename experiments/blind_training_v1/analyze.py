"""Search the frozen 4B outputs. Average the full training x search seed grid per problem."""

from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from experiments.blind_transfer_v1.common import (
    COUNT,
    SEEDS,
    code,
    inputs,
    BASE,
    MAN,
    require,
)
from experiments.blind_transfer_v1.replay import choose, sealed, version
from experiments.blind_transfer_v1.report import score_one, overview
from qihc.experiment_runtime.storage import load, digest, worker_lock
from .data import OUT, ARMS, RUNS, LOCK, paths, trained, run, revision, verify

PAIRS = {
    "sft": ("sft", "full"),
    "equal": ("equal", "full"),
    "shuffle": ("shuffle", "full"),
    "raw": ("guided", "raw"),
    "local": ("guided", "local"),
}


def destination(s, a):
    return run(s) / "decisions" / a


def report_path(s, a):
    return run(s) / "reports" / (a + ".json")


def metadata(s, a, cs):
    p = paths(s, a) / "frozen.json"
    f = load(p)
    t = trained(s, a)
    conf = load(t / "complete.json")
    require(
        digest(t / "adapter.pt") == conf["sha"] and conf["status"]["passed"], "weights"
    )
    require(
        f["settings"]
        == dict(
            adapter=digest(t / "complete.json"),
            data=digest(LOCK),
            seed=s,
            arm=a,
            run=revision(["train.py"]),
            decode=code(["preflight.py", "infer.py"]),
        ),
        "generation binding",
    )
    require(set(f["hashes"]) == {c["id"] for c in cs}, "case universe")
    return f, dict(
        source=digest(p),
        solver=version(),
        seeds=list(SEEDS),
        code=revision(["analyze.py"]),
    )


def retrieve(s, a, c, f):
    cid = c["id"]
    p = paths(s, a) / (cid + ".json")
    require(digest(p) == f["hashes"][cid], "generation hash")
    v = load(p)
    require(v["settings"] == f["settings"] and v["case_id"] == cid, "generation")
    return v


def one(item):
    s, a, c, h, cfg, lock = item
    cid = c["id"]
    z = retrieve(s, a, c, dict(hashes={cid: h}, settings=cfg))
    p = destination(s, a) / (cid + ".json")
    if p.exists():
        r = load(p)
        require(
            r["case"] == cid and r["lock"] == lock and r["prediction"] == h, "resume"
        )
        return digest(p)
    return sealed(
        p, dict(case=cid, prediction=h, lock=lock, **choose(c, z["value"]["model"]))
    )


def replay(s, a):
    _, cs = verify()
    f, lock = metadata(s, a, cs)
    tasks = [(s, a, c, f["hashes"][c["id"]], f["settings"], lock) for c in cs]
    with ProcessPoolExecutor(6) as pool:
        hashes = {
            c["id"]: h
            for c, h in zip(cs, pool.map(one, tasks, chunksize=2), strict=True)
        }
    p = destination(s, a) / "frozen.json"
    print(
        "DECISIONS",
        s,
        a,
        len(hashes),
        sealed(p, dict(lock=lock, hashes=hashes)),
        flush=True,
    )


def report(s, a):
    m, cs = inputs()
    f, lock = metadata(s, a, cs)
    dest = destination(s, a)
    p = dest / "frozen.json"
    dec = load(p)
    require(dec["lock"] == lock and set(dec["hashes"]) == set(f["hashes"]), "snapshot")
    for c in cs:
        cid = c["id"]
        require(digest(dest / (cid + ".json")) == dec["hashes"][cid], "decision hash")
        require(
            digest(paths(s, a) / (cid + ".json")) == f["hashes"][cid], "prediction hash"
        )
    refs = BASE / "results/E005-1.71-76_blind/references.json"
    require(digest(refs) == m["references"], "references")
    data = load(refs)
    rows = []
    for c in cs:
        cid = c["id"]
        r = load(dest / (cid + ".json"))
        require(r["prediction"] == f["hashes"][cid] and r["lock"] == lock, "row")
        rows.append(score_one(c, retrieve(s, a, c, f), r, data[cid]))
    out = dict(
        decisions=digest(p),
        seed=s,
        arm=a,
        manifest=digest(MAN),
        code=code(["report.py"]),
        rows=rows,
        overview=overview(rows),
    )
    print("SCORED", s, a, len(rows), sealed(report_path(s, a), out), flush=True)


def contrast(records, ds):
    """Keep all nine outcomes clustered under the same question."""
    ids = None
    hit = {}
    for s in RUNS:
        for a in ARMS:
            rows = [r for r in records[s, a] if r["dataset"] == ds]
            keys = [r["id"] for r in rows]
            if ids is None:
                ids = keys
            require(
                keys == ids and len(set(ids)) == COUNT[ds], "complete paired inputs"
            )
            for mode in ("full", "raw", "local"):
                x = np.asarray([r["hits"][mode] for r in rows])
                require(x.shape == (COUNT[ds], len(SEEDS)), "seed matrix")
                hit[s, a, mode] = x
    result = {}
    for label, (a, mode) in PAIRS.items():
        lhs = np.stack([hit[s, "guided", "full"] for s in RUNS])
        rhs = np.stack([hit[s, a, mode] for s in RUNS])
        r = lhs - rhs
        out = dict(
            n=len(ids),
            attempts=r.size,
            left=int(lhs.sum()),
            right=int(rhs.sum()),
            gain=int((r > 0).sum()),
            loss=int((r < 0).sum()),
            delta_by_seed=r.mean((1, 2)).tolist(),
        )
        if ds == "novel":
            out.update(paired([dict(id=cid) for cid in ids], r.mean((0, 2))))
        else:
            out["delta"] = float(r.mean())
        result[label] = out
    if ds == "novel":
        holm(list(result.values()))
    return result


def summarize():
    data, raw, values = {}, {}, {}
    for s in RUNS:
        for a in ARMS:
            f = report_path(s, a)
            t = load(f)
            require(
                t["decisions"] == digest(destination(s, a) / "frozen.json")
                and t["seed"] == s
                and t["arm"] == a
                and t["code"] == code(["report.py"])
                and t["manifest"] == digest(MAN),
                "report",
            )
            data[s, a] = t["rows"]
            raw[str(s) + "." + a] = digest(f)
            values[str(s) + "." + a] = {ds: t["overview"][ds] for ds in COUNT}
    tests = {ds: contrast(data, ds) for ds in COUNT}
    sha = sealed(OUT / "summary.json", dict(inputs=raw, counts=values, tests=tests))
    print("SUMMARY", sha)
    for ds, t in tests.items():
        for k, r in t.items():
            print(
                ds,
                k,
                r["left"],
                r["right"],
                round(r["delta"] * 100, 3),
                r.get("holm", "-"),
            )


def status():
    for s in RUNS:
        for a in ("sft", "bridge", "guided", "equal", "shuffle"):
            t = trained(s, a)
            count = len(list((t / "steps").glob("*.json")))
            detail = ""
            if a in ARMS:
                p = paths(s, a)
                d = destination(s, a)
                detail = (
                    len(list(p.glob("[ni]*.json"))),
                    (p / "frozen.json").exists(),
                    len(list(d.glob("[ni]*.json"))),
                    (d / "frozen.json").exists(),
                    report_path(s, a).exists(),
                )
            print(s, a, count, detail)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        status()
    elif cmd == "summarize":
        summarize()
    else:
        require(cmd in ("replay", "report"), "action")
        s = int(sys.argv[2])
        for a in sys.argv[3:] or ARMS:
            require(a in ARMS and s in RUNS, "seed or label")
            with worker_lock(destination(s, a) / "run.lock"):
                (replay if cmd == "replay" else report)(s, a)
