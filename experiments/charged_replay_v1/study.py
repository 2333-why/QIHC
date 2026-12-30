"""Strictly charged comparison with frozen early corrections and records."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from experiments.feedback_timing_v1 import observe, study as t
from experiments.conditional_dynamics_v1 import run as dyn
from experiments.paired_graphs_v1 import study as graph
from experiments.contract_feedback_v1.projection import project
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from qihc.generic.bounded import violations
from qihc.experiment_runtime.storage import (
    load,
    save,
    digest,
    value_digest,
    worker_lock,
)
from experiments.blind_transfer_v1 import replay as engine

require = t.require
OUT = t.ROOT / "E005-1.128_charged"
NEW = "ede82c9319f2729a059b2008eb47f6f937f330e2c3704161347bb467860648ca"
PAIRED = "98d4fcd2a26107eb982a42833cd37d60f275353134c150edc8abab9d38e31639"
POST = "df83de1b627b0647cc80e3af373c05c83b722eb6162d4e6c14dff4a55ad8dfd5"
SEEDS = tuple(t.base.SEEDS)
ARMS = ("raw", "local", "full", "greedy", "coin")
SOURCE = ("new", "paired")


def version():
    return value_digest(
        [
            t.version(),
            graph.panel.code(),
            digest(Path(dyn.__file__)),
            digest(Path(__file__)),
            NEW,
            PAIRED,
            POST,
            SEEDS,
        ]
    )


def design():
    cs = t.inputs()
    pred, _, _ = t.header("q32", cs)
    pf = t.OUT / "frozen.json"
    require(digest(pf) == NEW, "new archive")
    hashes = load(pf)["hashes"]["q32"]
    keys = {"new": [(c, pred["hashes"][c["id"]], hashes[c["id"]]) for c in cs]}
    require(
        digest(graph.LOCK) == PAIRED and digest(graph.OUT / "report.json") == POST,
        "graph manifest",
    )
    _, gs = graph.panel.inputs()
    r = load(graph.OUT / "report.json")
    a = graph.OUT / "predictions/frozen.json"
    b = graph.OUT / "traces/frozen.json"
    require(digest(a) == r["predictions"] and digest(b) == r["traces"], "graph digests")
    pp = load(a)["hashes"]
    dd = load(b)["hashes"]
    keys["paired"] = [(c, pp[c["id"]], dd[c["id"]]) for c in gs]
    require(len(cs) == 432 and len(gs) == 288, "fixed panel sizes")
    return keys


def paths(ds, c):
    if ds == "new":
        p = t.files("q32")[0] / (c["id"] + ".json")
        return p, t.record("q32", c)
    return graph.frozen.prediction(graph.OUT, c), graph.stored(c)


def select_paid(codes):
    """Each parallel step pays for two corners and a record, but not the sampled state."""
    if len(codes) == 2048:
        return codes
    require(len(codes) == 2640, "unexpected trajectory length")
    middle = codes[16:-256].reshape(37, 64)
    return np.concatenate([codes[:16], middle[:, :48].reshape(-1), codes[-256:]])


def dynamics(m, fac, cid, seed, mode):
    history = []

    def watch(spec, x):
        require(spec is m, "mixed candidate stream")
        history.append(x.copy())
        return violations(spec, x)

    with ExitStack() as scope:
        for mod in (*observe.OBSERVED, dyn):
            require(mod.violations is violations, "nested observer")
            scope.enter_context(patch.object(mod, "violations", watch))
        prefix = dyn.alternative(m, fac, cid, seed, mode)
        require(sum(map(len, history)) == 1792, "prefix charge")
        ans = dyn.after(m, fac, cid, seed, prefix, False)["program"]
    paid = observe.encode(np.vstack(history))
    code = int(observe.encode([ans])[0])
    require(len(paid) == 2048 and code in paid, "total charge")
    return paid, code


def arrays(data, arm, j):
    z = data["choices"][arm][j]
    codes = t.unpack(data["pools"][z["pool"]])
    paid = select_paid(codes)
    require(z["online"] in paid, "terminal assignment not charged")
    return paid, z["online"]


def run_one(m, y, data, g):
    if not m:
        require(all(not any(v) for v in data["choices"].values()), "parse failure")
        return dict(block=False, results=[])
    n = len(m["variables"])
    fac = engine.block(y)
    src = engine.block(m) if m != y else fac
    results = []
    for j, s in enumerate(SEEDS):
        a = {k: arrays(data, k, j) for k in ARMS[:3]}
        if fac is not None:
            paid, end = dynamics(y, fac, g, s, "gibbs")
            require(
                end == a["full"][1] and np.array_equal(paid, a["full"][0]),
                "strict heat-bath replay",
            )
            for mode in ("coin", "greedy"):
                a[mode] = dynamics(y, fac, g, s, mode)
        else:
            a["coin"] = a["greedy"] = a["full"]
        if m == y:
            require(
                a["raw"][1] == a["full"][1]
                and np.array_equal(a["raw"][0], a["full"][0]),
                "identical drafts",
            )
        elif src is not None:
            orig, end = dynamics(m, src, g, s, "gibbs")
            require(
                end == a["raw"][1] and np.array_equal(orig, a["raw"][0]),
                "strict draft replay",
            )
        x = observe.decode(a["raw"][0], n)
        inc = observe.decode(np.asarray([a["raw"][1]]), n)[0]
        late = observe.rank(y, x, inc)
        results.append(
            dict(
                pools={k: t.pack(v[0]) for k, v in a.items()},
                ends={k: v[1] for k, v in a.items()},
                late=late,
            )
        )
    return dict(block=fac is not None, results=results)


def dest(ds, i):
    return OUT / ds / (i + ".json")


def one(task):
    ds, c, ph, th, key = task
    i = c["id"]
    f = dest(ds, i)
    p, h = paths(ds, c)
    require(digest(p) == ph and digest(h) == th, "input digest")
    bind = dict(stage=ds, id=i, prediction=ph, history=th, source=key)
    if f.is_file():
        w = load(f)
        require(w["binding"] == bind and value_digest(w["data"]) == w["hash"], "resume")
    else:
        v = load(p)
        trace = load(h)
        data = trace["data"] if ds == "new" else trace["content"]["trace"]
        g = i if ds == "new" else c["graph"]
        require(i == v["case_id"] and data["id"] == g, "case and stream")
        m = v["value"]["model"]
        y, k = project(c["question"], m)
        require(data["kind"] == k, "post intervention")
        d = run_one(m, y, data, g)
        save(f, dict(binding=bind, data=d, hash=value_digest(d)))
    return digest(f)


def run():
    k = version()
    entries = design()
    locks = {}
    with ProcessPoolExecutor(3) as pool:
        for ds, items in entries.items():
            tasks = [(ds, *v, k) for v in items]
            locks[ds] = {}
            for j, (v, h) in enumerate(
                zip(items, pool.map(one, tasks, chunksize=2), strict=True), 1
            ):
                locks[ds][v[0]["id"]] = h
                if j % 48 == 0:
                    print(ds, j, flush=True)
    print(
        "SEALED",
        engine.sealed(OUT / "frozen.json", dict(code=k, hashes=locks)),
        flush=True,
    )


def mark(args):
    ds, c, ph, th, key, h, ref, old = args
    i = c["id"]
    f = dest(ds, i)
    require(h == digest(f), "decision change")
    z = load(f)
    require(
        z["binding"] == dict(stage=ds, id=i, prediction=ph, history=th, source=key)
        and value_digest(z["data"]) == z["hash"],
        "frozen row",
    )
    record = z["data"]
    row = dict(
        id=i,
        graph=c.get("graph", i),
        family=c["family"],
        block=record["block"],
        arms={},
    )
    require(
        i == old["id"]
        and len(record["results"]) == 3 * int(old["arms"]["full"]["size"][0] > 0),
        "validity",
    )
    for arm in ARMS:
        a = dict(online=[], oracle=[], corrected=[], feasible=[])
        for j in range(3):
            w = dict(online=0, oracle=0, corrected=0, online_feasible=0)
            if record["results"]:
                d = record["results"][j]
                y = t.unpack(d["pools"][arm])
                require(len(y) == 2048, "paid pool")
                choices = dict(online=d["ends"][arm])
                if arm == "raw":
                    choices["corrected"] = d["late"]
                w = observe.outcomes(ref, y, choices)
            a["online"].append(w["online"])
            a["feasible"].append(w["online_feasible"])
            a["oracle"].append(w["oracle"])
            if arm == "raw":
                a["corrected"].append(w["corrected"])
            if arm in ARMS[:3]:
                v = old["arms"][arm]
                require(
                    v["online"][j] == w["online"] and v["oracle"][j] >= w["oracle"],
                    "endpoint or coverage",
                )
        if arm != "raw":
            a.pop("corrected")
        row["arms"][arm] = a
    return row


def summarize(groups):
    results = {}
    main = []
    for ds, rows in groups.items():
        unit = sorted({x["graph"] for x in rows})
        require(len(unit) == (432 if ds == "new" else 72), "unit count")
        result = dict(
            programs=len(rows), block=sum(v["block"] for v in rows), arms={}, tests={}
        )

        def arr(k, measure):
            return np.asarray(
                [
                    [v["arms"][k][measure] for v in rows if v["graph"] == g]
                    for g in unit
                ],
                dtype=int,
            ).reshape(len(unit), -1)

        for arm in ARMS:
            result["arms"][arm] = {
                key: int(arr(arm, key).sum()) for key in rows[0]["arms"][arm]
            }
        for variant in ("greedy", "coin"):
            diff = arr("full", "online") - arr(variant, "online")
            z = paired([dict(id=i) for i in unit], diff.mean(axis=1))
            z.update(
                change=int(diff.sum()),
                wins=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
            )
            result["tests"][variant] = z
            main.append(z)
        if ds == "paired":
            changes = [graph.contrast(r) for r in rows]
            other = {}
            for name in changes[0]:
                mat = np.asarray(
                    [
                        [
                            x[name]
                            for r, x in zip(rows, changes, strict=True)
                            if r["graph"] == g
                        ]
                        for g in unit
                    ]
                )
                require(mat.shape == (72, 4, 3), "paired contrasts")
                other[name] = dict(
                    total=int(mat.sum()),
                    **paired([dict(id=g) for g in unit], mat.mean((1, 2))),
                )
            holm(list(other.values()))
            result["sensitivity"] = other
        results[ds] = result
    require(len(main) == 4, "primary family")
    holm(main)
    return results


def score():
    k = version()
    entries = design()
    archive = OUT / "frozen.json"
    frozen = load(archive)
    require(frozen["code"] == k, "code")
    data = {}
    with ProcessPoolExecutor(3) as pool:
        for ds, items in entries.items():
            if ds == "new":
                root = t.base.OUT
                pin = load(t.base.MAN)["references"]
                f = t.OUT / "rows.json"
                require(
                    digest(f)
                    == "31a115bae96982d7dd1d0fc97be050499eceea57ad3d8c8bc066fdd7a5849c1a",
                    "old endpoints",
                )
                old = load(f)["q32"]
            else:
                root = graph.OUT
                pin = load(graph.LOCK)["refs"]
                f = root / "rows.json"
                require(
                    digest(f) == load(root / "report.json")["rows"], "paired endpoints"
                )
                old = load(f)
            ref = root / "references.json"
            require(digest(ref) == pin, "reference mismatch")
            refs = load(ref)
            cache = {r["id"]: r for r in old}
            tasks = [
                (
                    ds,
                    c,
                    p,
                    h,
                    k,
                    frozen["hashes"][ds][c["id"]],
                    refs[c["id"]],
                    cache[c["id"]],
                )
                for c, p, h in items
            ]
            data[ds] = list(pool.map(mark, tasks, chunksize=3))
            print("SCORED", ds, len(data[ds]), flush=True)
    report = dict(
        code=k,
        archive=digest(archive),
        rows=engine.sealed(OUT / "rows.json", data),
        groups=summarize(data),
    )
    print("REPORT", engine.sealed(OUT / "report.json", report), report["rows"])
    for ds, v in report["groups"].items():
        print(
            ds, v["arms"], [(u, q["delta"], q["holm"]) for u, q in v["tests"].items()]
        )


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        for ds in SOURCE:
            print(ds, len(list((OUT / ds).glob("*.json"))))
        print(
            "frozen",
            (OUT / "frozen.json").is_file(),
            "report",
            (OUT / "report.json").is_file(),
        )
    else:
        with worker_lock(OUT / "worker.lock"):
            dict(replay=run, score=score)[cmd]()
