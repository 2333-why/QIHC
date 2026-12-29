"""Freeze full price-controlled decisions before either reference or label is read."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from experiments.blind_transfer_v1 import common as blind
from experiments.capacity_readout_v1 import run as parent
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .price import ALL, CONTROLS, applies, solve
from .dataset import (
    OUT,
    R,
    LOCK,
    kp,
    digest,
    load,
    require,
    save,
    sealed,
    value_digest,
    verify,
    worker_lock,
)

MODES = ("generated", "kplib", "reserved")


def inputs(mode):
    require(mode in MODES, "mode")
    code = {
        f: digest(Path(__file__).parent / (f + ".py"))
        for f in (
            "price",
            "run",
            "dataset",
            "../capacity_readout_v1/capacity",
            "../capacity_readout_v1/run",
        )
    }
    key = dict(mode=mode, seeds=list(blind.SEEDS), code=code)
    if mode == "reserved":
        return verify(), dict(key, inputs=digest(LOCK))
    cs, old = parent.inputs(mode)
    if mode == "kplib":
        # Four nonpositive-weight inputs are outside the registered gate.
        archive = kp.OUT / "kplib/frozen.json"
        require(
            digest(archive)
            == "31e4a3ee8dc0710238bdebecd670ee7f8549400262f0f38db90eb238993b2be0",
            "incumbents",
        )
        files = load(archive)["hashes"]
        for c in cs:
            if min(c["weight"]) == 0:
                p = parent.name(mode, c)
                require(files[c["id"]] == digest(p), "backup")
                c["expected"] = [r["solutions"]["baseline"] for r in load(p)["records"]]
    return cs, dict(key, inputs=value_digest(old))


def name(mode, c):
    return OUT / mode / "choices" / (c["id"] + ".json")


def one(args):
    mode, c, h = args
    k = dict(version=h, id=c["id"], item=value_digest(c))
    f = name(mode, c)
    if f.is_file():
        require(load(f)["binding"] == k, "stale decisions")
    else:
        m = c["model"] if mode == "generated" else kp.as_model(c)
        rows = [
            solve(m, c["id"], s, c["expected"][i] if "expected" in c else None)
            for i, s in enumerate(blind.SEEDS)
        ]
        if mode == "reserved":
            require(all(v["selected"] for v in rows), "new input unsupported")
        save(f, dict(binding=k, rows=rows))
    return digest(f)


def replay(mode):
    cs, key = inputs(mode)
    h = value_digest(key)
    tasks = ((mode, c, h) for c in cs)
    hashes = {}
    with ProcessPoolExecutor(6) as pool:
        for i, (c, v) in enumerate(
            zip(cs, pool.map(one, tasks, chunksize=3), strict=True), 1
        ):
            hashes[c["id"]] = v
            if i % 200 == 0:
                print("DONE", mode, i, flush=True)
    print(
        "SEALED", mode, sealed(OUT / mode / "frozen.json", dict(key=key, hashes=hashes))
    )


def aggregate(rows, test=False):
    clocks = [t for r in rows if r["selected"] for t in r["clocks"]]
    arms, values = {}, {}
    for a in ALL:
        x = np.asarray([r["out"][a] for r in rows])
        require(x.shape == (len(rows), 3, 3), "grid")
        values[a] = x[:, :, 0]
        arms[a] = dict(
            quality=float(values[a].mean()),
            hits=int(x[:, :, 1].sum()),
            feasible=int(x[:, :, 2].sum()),
            quality_by_seed=values[a].mean(0).tolist(),
            hits_by_seed=x[:, :, 1].sum(0).astype(int).tolist(),
        )
    stats = dict(
        n=len(rows),
        selected=sum(r["selected"] for r in rows),
        runs=3 * len(rows),
        arms=arms,
    )
    if clocks:
        times = {k: float(np.median([c[k] for c in clocks]) * 1000) for k in clocks[0]}
        for k in ("priced", "uniform", "zero", "shift", "perturb"):
            times[k + "_total"] = float(
                np.median(
                    [
                        c["anchor"] + c["common"] + c[k + "_draw"] + c[k + "_read"]
                        for c in clocks
                    ]
                )
                * 1000
            )
        stats["median_ms"] = times
    if test:
        tests = {}
        for ctrl in CONTROLS:
            d = values["priced"] - values[ctrl]
            t = paired([dict(id=r["id"]) for r in rows], d.mean(1))
            tests[ctrl] = dict(t, wins=int((d > 0).sum()), losses=int((d < 0).sum()))
        holm(list(tests.values()))
        stats["tests"] = tests
    return stats


def report(mode):
    cs, key = inputs(mode)
    path = OUT / mode / "frozen.json"
    q = load(path)
    require(q["key"] == key and len(q["hashes"]) == len(cs), "snapshot")
    recorded = []
    h = value_digest(key)
    for c in cs:
        p = name(mode, c)
        require(digest(p) == q["hashes"][c["id"]], "row")
        z = load(p)
        require(
            z["binding"] == dict(version=h, id=c["id"], item=value_digest(c)),
            "input hash",
        )
        recorded.append(z["rows"])
    ext = mode != "generated"
    if ext:
        lock = LOCK if mode == "reserved" else kp.LOCK
        refs = load(lock)["hashes"]
    else:
        source = blind.OUT / "references.json"
        require(digest(source) == load(blind.MAN)["references"], "reference source")
        truth = load(source)
    rows = []
    for c, recs in zip(cs, recorded, strict=True):
        cid = c["id"]
        if ext:
            src = lock.parent / "references" / (cid + ".json")
            require(digest(src) == refs[cid], "optimal values")
            opt = load(src)["cp" if mode == "reserved" else "value"]
        values = {a: [] for a in ALL}
        for r in recs:
            for a, x in r["solutions"].items():
                v = (
                    parent.kpscore(c, x, opt)
                    if ext
                    else parent.original_score(truth[cid], x)
                )
                values[a].append(v)
        rows.append(
            dict(
                id=cid,
                out=values,
                selected=recs[0]["selected"],
                clocks=[r["time"] for r in recs],
                group=str(c["n"]) if ext else c["dataset"],
                family=c["series"] if ext else c["family"],
            )
        )
    stats = {}
    if ext:
        stats["all"] = aggregate(rows, mode == "reserved")
    for dim in ("group", "family"):
        for k in sorted({r[dim] for r in rows}):
            stats[k] = aggregate([r for r in rows if r[dim] == k])
    sha = sealed(OUT / mode / "report.json", dict(source=digest(path), scores=stats))
    print("REPORT", mode, sha)
    for k in ("all", "50", "100") if ext else ("novel", "KP", "coil"):
        print(
            k,
            stats[k]["n"],
            [
                (a, x["hits"], round(x["quality"] * 100, 4))
                for a, x in stats[k]["arms"].items()
            ],
        )


if __name__ == "__main__":
    cmd, mode = sys.argv[1:]
    require(mode in MODES and cmd in ("status", "replay", "report"), "arguments")
    d = OUT / mode
    if cmd == "status":
        print(
            mode,
            len(list((d / "choices").glob("*.json"))),
            (d / "frozen.json").exists(),
            (d / "report.json").exists(),
        )
    else:
        with worker_lock(d / "worker.lock"):
            (replay if cmd == "replay" else report)(mode)
