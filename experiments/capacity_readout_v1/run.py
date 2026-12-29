"""Append-only candidate files and a separate original-task evaluation."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from experiments.blind_transfer_v1 import common as blind
from experiments.blind_transfer_v1 import replay as prior
from experiments.contract_feedback_v1.projection import project
from experiments.confirm_v1.score import bits
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from qihc.experiment_runtime.storage import value_digest
from .dataset import (
    OUT,
    LOCK,
    external,
    as_model,
    digest,
    load,
    save,
    require,
    sealed,
    worker_lock,
)
from .capacity import solve, METHODS

PRED = "847df9c51eb526a42da56ad46b8536377c2ea36d5b5b5c111206fb6bf36f9ea7"
DEC = "32effe106131c5017c8bd7322507d66a0f0d83a66bf672f8559ebd815211aa06"


def inputs(mode):
    code = {
        p: digest(Path(__file__).with_name(p + ".py"))
        for p in ("capacity", "dataset", "run")
    }
    # Only this identified 504-row archive predates the score tuple fix.
    frozen = OUT / mode / "frozen.json"
    if (
        mode == "generated"
        and frozen.is_file()
        and digest(frozen)
        == "395a3e912eeeb27185aea132fab43e35007290530585da322f80af714ce41dd1"
    ):
        code["run"] = "141afef320e2d4e1ef465fee805a61076906c00fa7bd38dedb1374929d439ee2"
    cfg = dict(mode=mode, code=code, seeds=list(blind.SEEDS), policy=prior.version())
    if mode == "kplib":
        return external(), dict(cfg, source=digest(LOCK))
    require(mode == "generated", "input type")
    _, cases = blind.inputs()
    token, h = prior.manifest("fresh", cases)
    d = prior.archive("fresh")
    require(h == PRED and digest(d) == DEC, "archive")
    locked = load(d)
    rows = []
    for c in cases:
        cid = c["id"]
        p = blind.pred("fresh", c)
        f = blind.decision("fresh", c)
        require(
            digest(p) == token["hashes"][cid] and digest(f) == locked["hashes"][cid],
            "frozen predictions",
        )
        record = load(f)
        m, kind = project(c["question"], load(p)["value"]["model"])
        require(
            value_digest(m) == record["model"]
            and kind == record["kind"]
            and record["case"] == cid
            and record["prediction"] == digest(p),
            "post",
        )
        rows.append(
            dict(
                id=cid,
                model=m,
                expected=record["out"]["full"],
                dataset=c["dataset"],
                family=c["family"],
            )
        )
    return rows, dict(cfg, source=PRED, decision=DEC)


def name(mode, c):
    return OUT / mode / "choices" / (c["id"] + ".json")


def one(task):
    mode, c, rev = task
    f = name(mode, c)
    key = dict(version=rev, id=c["id"], source=value_digest(c))
    if f.exists():
        require(load(f)["key"] == key, "stale output")
    else:
        ext = mode == "kplib"
        m = as_model(c) if ext else c["model"]
        values = [
            solve(m, c["id"], s, None if ext else c["expected"][j], ext)
            for j, s in enumerate(blind.SEEDS)
        ]
        save(f, dict(key=key, records=values))
    return digest(f)


def replay(mode):
    data, key = inputs(mode)
    rev = value_digest(key)
    hashes = {}
    with ProcessPoolExecutor(6) as pool:
        tasks = ((mode, c, rev) for c in data)
        for i, (c, h) in enumerate(
            zip(data, pool.map(one, tasks, chunksize=4), strict=True), 1
        ):
            hashes[c["id"]] = h
            if i % 100 == 0:
                print("DONE", mode, i, flush=True)
    print(
        "SEALED", mode, sealed(OUT / mode / "frozen.json", dict(key=key, hashes=hashes))
    )


def original_score(ref, x):
    hit, feasible, _ = bits(ref, x)
    return int(hit), int(hit), int(feasible)


def kpscore(c, x, opt):
    require(len(x) == c["n"] and set(x) <= {0, 1}, "decision")
    wt = sum(i * w for i, w in zip(x, c["weight"], strict=True))
    prof = (
        sum(i * p for i, p in zip(x, c["profit"], strict=True))
        if wt <= c["capacity"]
        else 0
    )
    require(prof <= opt, "bound")
    return prof / opt, int(prof == opt), int(wt <= c["capacity"])


def summary(rows, tests=False):
    result = dict(
        n=len(rows), runs=3 * len(rows), selected=sum(r["selected"] for r in rows)
    )
    result["arms"] = {}
    grid = {}
    for a in METHODS:
        v = np.array([r["values"][a] for r in rows])
        require(v.shape == (len(rows), 3, 3), "data grid")
        grid[a] = v[:, :, 0]
        result["arms"][a] = dict(
            quality=float(grid[a].mean()),
            hits=int(v[:, :, 1].sum()),
            feasible=int(v[:, :, 2].sum()),
            seed_quality=grid[a].mean(0).tolist(),
            seed_hits=v[:, :, 1].sum(0).astype(int).tolist(),
        )
    if tests:
        result["tests"] = {}
        for ctrl in ("baseline", "visited", "uniform"):
            d = grid["proposals"] - grid[ctrl]
            result["tests"][ctrl] = dict(
                paired([dict(id=r["id"]) for r in rows], d.mean(1)),
                wins=int((d > 0).sum()),
                losses=int((d < 0).sum()),
            )
        holm(list(result["tests"].values()))
    timing = [t for r in rows if r["selected"] for t in r["timing"]]
    if timing:
        result["median_ms"] = {}
        for k in (
            "baseline",
            "proposals",
            "visited",
            "uniform",
            "greedy",
            "draw_uniform",
            "masks",
        ):
            values = [
                t[k] + (t["masks"] if k in ("proposals", "visited", "uniform") else 0)
                for t in timing
            ]
            result["median_ms"][k] = float(np.median(values) * 1000)
    return result


def report(mode):
    data, key = inputs(mode)
    path = OUT / mode / "frozen.json"
    snapshot = load(path)
    require(snapshot["key"] == key and len(snapshot["hashes"]) == len(data), "coverage")
    recorded = []
    for c in data:
        f = name(mode, c)
        require(snapshot["hashes"][c["id"]] == digest(f), "decision")
        r = load(f)
        require(
            r["key"]
            == dict(version=value_digest(key), id=c["id"], source=value_digest(c)),
            "binding",
        )
        recorded.append(r["records"])
    ext = mode == "kplib"
    if ext:
        hashes = load(LOCK)["hashes"]
    else:
        ref = blind.OUT / "references.json"
        require(digest(ref) == load(blind.MAN)["references"], "original tasks")
        truth = load(ref)
    rows = []
    for c, recs in zip(data, recorded, strict=True):
        cid = c["id"]
        if ext:
            p = OUT / "kplib/references" / (cid + ".json")
            require(digest(p) == hashes[cid], "optimal values")
            opt = load(p)["value"]
        values = {a: [] for a in METHODS}
        require(
            len(recs) == 3 and all(z["selected"] == recs[0]["selected"] for z in recs),
            "records",
        )
        for r in recs:
            for a, x in r["solutions"].items():
                if ext:
                    v = kpscore(c, x, opt)
                else:
                    v = original_score(truth[cid], x)
                values[a].append(v)
        if ext:
            for a in ("visited", "uniform", "one", "proposals"):
                require(
                    all(
                        v[0] >= b[0]
                        for v, b in zip(values[a], values["baseline"], strict=True)
                    ),
                    "incumbent",
                )
        rows.append(
            dict(
                id=cid,
                family=c["series"] if ext else c["family"],
                group=str(c["n"]) if ext else c["dataset"],
                values=values,
                selected=recs[0]["selected"],
                timing=[r["time"] for r in recs],
            )
        )
    stats = {}
    if ext:
        stats["all"] = summary(rows, True)
        for field in ("family", "group"):
            for k in sorted({r[field] for r in rows}):
                stats[k] = summary([r for r in rows if r[field] == k])
    else:
        for ds, count in blind.COUNT.items():
            g = [r for r in rows if r["group"] == ds]
            require(len(g) == count, "all rows")
            stats[ds] = summary(g)
        kp = [r for r in rows if r["group"] == "novel" and r["family"] == "KP"]
        require(len(kp) == 72, "development group")
        stats["KP"] = summary(kp)
    h = sealed(
        OUT / mode / "report.json",
        dict(source=digest(path), scorer=digest(Path(__file__)), scores=stats),
    )
    print("REPORT", mode, h)
    for g in ("all", "50", "100") if ext else ("novel", "KP", "coil"):
        r = stats[g]
        print(
            g,
            r["n"],
            r["selected"],
            [
                (a, x["hits"], round(100 * x["quality"], 4))
                for a, x in r["arms"].items()
            ],
        )
        if "tests" in r:
            print(r["tests"])


if __name__ == "__main__":
    cmd, mode = sys.argv[1:]
    require(mode in ("generated", "kplib"), "mode")
    root = OUT / mode
    if cmd == "status":
        print(
            mode,
            len(list((root / "choices").glob("*.json"))),
            (root / "frozen.json").exists(),
            (root / "report.json").exists(),
        )
    else:
        require(cmd in ("replay", "report"), "action")
        with worker_lock(root / "worker.lock"):
            (replay if cmd == "replay" else report)(mode)
