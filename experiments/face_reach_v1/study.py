"""Bound all possible point selectors and schedules on the same draft states."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    value_digest,
    worker_lock,
)
from experiments.contract_feedback_v1.report import canonical
from experiments.field_control_v1 import study as f
from experiments.field_control_v1.study import (
    old,
    t,
    graph,
    observe,
    engine,
    paired,
    holm,
    require,
)

OUT = t.ROOT / "E005-1.133_faces"
MAN = "86894df3a8dec0b96b79ba50ca81b803f320299258c688d37533b48941939c19"
GOAL = {
    "new": "cdf76d573f54fa29ca48172c2bb76a54c47fd478cae7ea218b23962578437c94",
    "paired": "f481ff0eed035e94d1cb3072c447da047eb5a0d1db81c080d06974c397372bcc",
}
PRIMARY = ("explicit", "orders")


def version():
    return value_digest(
        dict(
            code=digest(Path(__file__)),
            history=f.version(),
            frozen=MAN,
            goals=GOAL,
            tests=PRIMARY,
        )
    )


def reachable(goals, initial, free):
    """Does some original optimum agree with a boundary on all fixed bits?"""
    delta = np.bitwise_xor(goals[:, None], initial[None, :])
    return bool(np.any((delta & ~free[None, :]) == 0))


def verify_completion(y, lo, hi, sampled, record):
    """Recompute the signed minimizer of every cut face from its interactions."""
    fac = engine.block(y)
    _, _, q, b, sign = fac
    n = len(b)
    lower = observe.decode(lo, n)
    free = observe.decode(lo ^ hi, n)
    require(
        not y["constraints"] and not np.any((free @ np.abs(q)) * free),
        "independent set",
    )
    draws = observe.decode(sampled, n)
    dc = sign * (b + lower @ q)
    act = np.where(dc == 0, draws, dc < 0)
    require(
        np.array_equal(observe.encode(lower | (free * act)), record),
        "independent readout",
    )


def evidence(m, y, g, s, a, goals, exact):
    if not m:
        require(not a["paid"] and not a["prefix"], "empty")
        return dict(
            valid=0,
            exact=0,
            raw=0,
            late=0,
            explicit=0,
            orders=0,
            faces=0,
            native=0,
            answer=None,
            witness=None,
        )
    raw = t.unpack(a["paid"]["raw"])
    n = len(m["variables"])
    terminal = observe.decode(np.asarray([a["end"]["raw"]]), n)[0].tolist()
    z = observe.trace(m, g, s, True, terminal)
    require(
        len(z) == 2640 and np.array_equal(old.select_paid(z), raw), "same paid history"
    )
    # Each row contains 16 low corners, 16 high corners, 16 records and 16 samples.
    part = z[16:-256].reshape(37, 4, 16)
    lo, hi, prior, draw = [v.reshape(-1) for v in part.transpose(1, 0, 2)]
    initial = np.concatenate([z[:16], draw[:-16]])
    free = lo ^ hi
    changed = initial ^ draw
    require(np.all((lo & free) == 0) and np.all(free != 0), "binary corners")
    for mask in (initial, draw, prior):
        require(np.all((mask & ~free) == lo), "fixed bits")
    other = t.unpack(a["paid"]["native"])
    require(
        np.array_equal(raw[:16], other[:16])
        and np.array_equal(f.boundaries(raw), f.boundaries(other)),
        "common boundary",
    )
    records = other[16:1792].reshape(37, 48)[:, 32:].ravel()
    verify_completion(y, lo, hi, draw, records)
    best = a["prefix"]["native"]
    require(best == f.prefix(y, other), "frozen prefix")
    require(
        a["prefix"]["raw"] in raw[:1792] and a["prefix"]["late"] in raw[:1792],
        "explicit decisions",
    )
    explicit = bool(np.isin(z[:-256], goals).any())
    orders = explicit or reachable(goals, initial, changed)
    faces = reachable(goals, initial, free)
    native = best in goals
    require(explicit <= orders <= faces and native <= faces, "inclusion")
    if exact:
        require(native == faces, "exact transfer")
    witness = None
    if native and not orders:
        candidates = np.flatnonzero(records == best)
        require(len(candidates) > 0, "a new point")
        j = int(candidates[0])
        frozen = (int(initial[j]) ^ int(best)) & ~int(changed[j])
        require(int(frozen) > 0 and int(frozen) & ~int(free[j]) == 0, "missed flip")
        witness = dict(
            step=j // 16 + 1,
            chain=j % 16,
            start=int(initial[j]),
            draw=int(draw[j]),
            low=int(lo[j]),
            high=int(hi[j]),
            prior=int(prior[j]),
            unsampled=int(frozen),
        )
    return dict(
        valid=1,
        exact=exact,
        raw=int(a["prefix"]["raw"] in goals),
        late=int(a["prefix"]["late"] in goals),
        explicit=int(explicit),
        orders=int(orders),
        faces=int(faces),
        native=int(native),
        answer=best,
        witness=witness,
    )


def path(ds, i):
    return OUT / ds / (i + ".json")


def one(args):
    ds, c, ph, th, h, targets, gold, key = args
    i = c["id"]
    bind = f.binding(ds, c, ph, th, f.version())
    prediction = old.paths(ds, c)[0]
    require(digest(prediction) == ph and digest(f.path(ds, i)) == h, "history digests")
    b = dict(id=i, graph=bind["graph"], source=h, key=key)
    dest = path(ds, i)
    if dest.is_file():
        z = load(dest)
        require(
            z["binding"] == b and value_digest(z["data"]) == z["hash"], "cached content"
        )
        return z["data"], digest(dest)
    series = f.read(f.path(ds, i), bind)
    m = load(prediction)["value"]["model"]
    y = old.project(c["question"], m)[0]
    exact = int(canonical(y) == canonical(gold))
    goals = np.asarray(targets, dtype=np.uint32)
    require(len(goals) > 0 and len(np.unique(goals)) == len(goals), "goal set")
    rows = []
    for seed, a in zip(f.SEEDS, series["trials"], strict=True):
        info = evidence(m, y, b["graph"], seed, a, goals, exact)
        rows.append(dict(id=i, graph=b["graph"], seed=seed, **info))
    save(dest, dict(binding=b, data=rows, hash=value_digest(rows)))
    return rows, digest(dest)


def summarize(rows, seeds):
    rows = [r for r in rows if r["seed"] in seeds]
    units = sorted({r["graph"] for r in rows})
    require(
        len(units) == 72
        and len(rows)
        == len({(r["graph"], r["seed"]) for r in rows})
        == 72 * len(seeds),
        "graphs",
    )
    counts = {
        k: sum(a[k] for a in rows)
        for k in (
            "valid",
            "exact",
            "raw",
            "late",
            "explicit",
            "orders",
            "faces",
            "native",
        )
    }
    tests = {}
    if seeds == f.REPEAT:
        for k in PRIMARY:
            d = np.asarray(
                [[x["native"] - x[k] for x in rows if x["graph"] == g] for g in units]
            )
            stat = paired([dict(id=g) for g in units], d.mean(1))
            tests[k] = dict(wins=int((d > 0).sum()), losses=int((d < 0).sum()), **stat)
    return dict(n=len(rows), counts=counts, tests=tests)


def run():
    p = f.OUT / "frozen.json"
    require(digest(p) == MAN, "field lock")
    meta = load(p)
    require(meta["version"] == f.version(), "source version")
    key = version()
    groups = {}
    rows = {}
    hashes = {}
    tests = []
    with ProcessPoolExecutor(3) as pool:
        for ds, cases in f.design().items():
            targets = (
                t.ROOT / "E005-1.131_attainable" / (ds.capitalize() + "_optima.json")
            )
            require(digest(targets) == GOAL[ds], "reference masks")
            goals = load(targets)
            root, man, label = (
                (t.base.OUT, t.base.MAN, "references")
                if ds == "new"
                else (graph.OUT, graph.LOCK, "refs")
            )
            require(
                digest(root / "references.json") == load(man)[label], "reference models"
            )
            refs = load(root / "references.json")
            jobs = [
                (
                    ds,
                    c,
                    ph,
                    th,
                    meta["hashes"][ds][c["id"]],
                    goals[c["id"]],
                    refs[c["id"]]["gold"],
                    key,
                )
                for c, ph, th in cases
            ]
            rows[ds] = []
            hashes[ds] = {}
            for j, (v, h) in enumerate(pool.map(one, jobs), 1):
                rows[ds].extend(v)
                hashes[ds][v[0]["id"]] = h
                if j % 18 == 0:
                    print("AUDIT", ds, j, flush=True)
            groups[ds] = dict(
                original=summarize(rows[ds], old.SEEDS),
                repeat=summarize(rows[ds], f.REPEAT),
            )
            tests.extend(groups[ds]["repeat"]["tests"].values())
    require(len(tests) == 4, "test count")
    holm(tests)
    report = dict(
        code=key,
        field=MAN,
        goals=GOAL,
        groups=groups,
        rows=engine.sealed(OUT / "rows.json", rows),
        digest=engine.sealed(OUT / "frozen.json", dict(key=key, hashes=hashes)),
    )
    print("REPORT", engine.sealed(OUT / "report.json", report), report["rows"])
    for name, z in groups.items():
        print(
            name,
            z["repeat"]["counts"],
            [(k, r["delta"], r["holm"]) for k, r in z["repeat"]["tests"].items()],
        )


if __name__ == "__main__":
    if sys.argv[1] == "status":
        print({ds: len(list((OUT / ds).glob("*.json"))) for ds in GOAL})
        print("report", (OUT / "report.json").is_file())
    else:
        require(sys.argv[1] == "run", "command")
        with worker_lock(OUT / "worker.lock"):
            run()
