"""Cut fields on held software paths. The scoring pass alone reads references."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    value_digest,
    worker_lock,
)
from qihc.generic.factor_search import objective_scale
from experiments.charged_replay_v1 import study as old
from experiments.charged_replay_v1.study import (
    dyn,
    engine,
    t,
    graph,
    observe,
    require,
    paired,
    holm,
)

OUT = t.ROOT / "E005-1.132_field"
REPEAT = tuple(range(198101, 198117))
SEEDS = old.SEEDS + REPEAT
ARMS = ("raw", "late", "native", "common", "full")
MODES = ("common", "native")
PINS = {"new": old.NEW, "paired": old.PAIRED}


def version():
    return value_digest(
        dict(prior=old.version(), file=digest(Path(__file__)), arms=ARMS, seeds=SEEDS)
    )


def design():
    out = {}
    for panel, items in old.design().items():
        use = [i for i in items if i[0]["family"] == "MAXCUT"]
        require(len(use) == len({q["id"] for q, _, _ in use}) == 72, "all cut problems")
        out[panel] = use
    require(out.keys() == PINS.keys(), "panels")
    return out


def path(panel, i):
    return OUT / panel / (i + ".json")


def relation(draft, fixed):
    """Return the change of units and original signed linear error."""
    _, adj, q, b, sign = draft
    _, links, Q, B, direction = fixed
    require(sign == direction and np.array_equal(adj, links), "same interactions")
    unit = 1 if np.array_equal(q, Q) else 2
    require(
        np.array_equal(q * unit, Q) and np.all(2 * B == -Q.sum(0)), "exchange identity"
    )
    err = sign * (b + q.sum(0) / 2)
    require(np.array_equal(unit * err, sign * (unit * b - B)), "units")
    return unit, err


def hybrid(m, y, fac, fixed, g, s, mode):
    """Change only the logit of a transition. Residuals and readout still come from y."""
    require(
        mode in MODES and not m["constraints"] and not y["constraints"],
        "unconstrained cut",
    )
    unit, err = relation(fac, fixed)
    q, b, sign = fac[2:]
    scale = objective_scale(m if mode == "native" else y)
    step = 1 if mode == "native" else unit
    original = dyn.corners
    counts = []

    def mixed(spec, info, x, free, denom):
        require(
            spec is y and info is fixed and scale == denom, "readout or normalization"
        )
        _, dv, dc = original(spec, info, x, free, denom)
        require(not dv.any(), "unexpected row")
        # The interaction matrix vanishes on the entire free block.
        field = sign * (b[free] + x @ q[:, free])
        opposite = sign * (b[free] + (1 - x) @ q[:, free])
        require(np.all(field + opposite == 2 * err[free]), "opposite bias")
        require(np.all(dc + unit * err[free] == unit * field), "corrected logit")
        counts.append(field.size)
        return step * field / denom, dv, dc

    # The prefix record is compared lexicographically. Scaling all of its
    # objective values by the same positive denominator preserves the order.
    with (
        patch.object(dyn, "corners", mixed),
        patch.object(dyn, "objective_scale", lambda _: scale),
    ):
        result = old.dynamics(y, fixed, g, s, "gibbs")
    require(len(counts) == 37, "number of block calls")
    return result, sum(counts)


def boundaries(paid):
    return paid[16:1792].reshape(37, 48)[:, :32]


def prefix(m, paid):
    """Original tie order, scoring only the initialization and 37 records."""
    z = np.concatenate([paid[:16], paid[16:1792].reshape(37, 48)[:, 32:].ravel()])
    x = observe.decode(z, len(m["variables"]))
    return observe.rank(m, x, x[0])


def run_one(m, y, g, s):
    if m is None:
        require(y is None, "failed draft")
        return dict(paid={}, end={}, prefix={}, terms=0)
    fac, fixed = engine.block(m), engine.block(y)
    require((fac is None) == (fixed is None), "block activation")

    def play(model, f):
        if f is not None:
            return old.dynamics(model, f, g, s, "gibbs")
        x = engine.policy(model, g, s, False)[0]
        codes = observe.trace(model, g, s, True, x)
        require(len(codes) == 2048, "single-site")
        return codes, int(observe.encode([x])[0])

    controls = {"raw": play(m, fac)}
    controls["full"] = controls["raw"] if m == y else play(y, fixed)
    terms = 0
    if fac is not None and m != y:
        for mode in MODES:
            controls[mode], units = hybrid(m, y, fac, fixed, g, s, mode)
            require(not terms or units == terms, "shared blocks")
            terms = units
        raw, native = controls["raw"][0], controls["native"][0]
        require(
            np.array_equal(raw[:16], native[:16])
            and np.array_equal(boundaries(raw), boundaries(native)),
            "draft chain",
        )
    else:
        controls.update({k: controls["full"] for k in MODES})
    raw, end = controls["raw"]
    n = len(m["variables"])
    late = observe.rank(
        y, observe.decode(raw, n), observe.decode(np.asarray([end]), n)[0]
    )
    # The late arm reuses the raw record's prefix archive, as well as its final pool.
    pre = {
        k: prefix(m if k == "raw" else y, v[0]) if fac is not None else None
        for k, v in controls.items()
    }
    pre["late"] = (
        observe.rank(
            y,
            observe.decode(raw[:1792], n),
            observe.decode(np.asarray([pre["raw"]]), n)[0],
        )
        if fac is not None
        else None
    )
    return dict(
        paid={k: t.pack(p) for k, (p, _) in controls.items()},
        end=dict({k: x for k, (_, x) in controls.items()}, late=late),
        prefix=pre,
        terms=terms,
    )


def binding(ds, c, ph, th, version):
    return dict(
        panel=ds,
        id=c["id"],
        graph=c.get("graph", c["id"]),
        prediction=ph,
        trajectory=th,
        version=version,
    )


def read(f, b):
    z = load(f)
    require(z["binding"] == b and value_digest(z["data"]) == z["hash"], "old row")
    return z["data"]


def replay_one(task):
    ds, c, ph, th, v = task
    b = binding(*task)
    f = path(ds, c["id"])
    p, h = old.paths(ds, c)
    require(digest(p) == ph and digest(h) == th, "source digest")
    if f.is_file():
        read(f, b)
        return digest(f)
    raw, x = load(p), load(h)
    trace = x["data"] if ds == "new" else x["content"]["trace"]
    require(c["id"] == raw["case_id"] and trace["id"] == b["graph"], "case id")
    m = raw["value"]["model"]
    y, kind = old.project(c["question"], m)
    require(kind in ("sym", "none") and kind == trace["kind"], "cut")
    data = dict(
        valid=m is not None,
        changed=m != y,
        block=engine.block(m) is not None,
        trials=[],
    )
    for i, s in enumerate(SEEDS):
        trial = run_one(m, y, b["graph"], s)
        if i < len(old.SEEDS):
            for arm in ("raw", "full"):
                if m is not None:
                    a, z = old.arrays(trace, arm, i)
                    require(
                        np.array_equal(a, t.unpack(trial["paid"][arm]))
                        and z == trial["end"][arm],
                        "original trial",
                    )
                else:
                    require(not trace["choices"][arm][i], "invalid before")
        data["trials"].append(trial)
    save(f, dict(binding=b, data=data, hash=value_digest(data)))
    return digest(f)


def replay():
    v = version()
    manifest = {}
    with ProcessPoolExecutor(3) as pool:
        for ds, items in design().items():
            tasks = [(ds, *a, v) for a in items]
            out = {}
            for j, (task, h) in enumerate(
                zip(tasks, pool.map(replay_one, tasks), strict=True), 1
            ):
                out[task[1]["id"]] = h
                if j % 12 == 0:
                    print("STORED", ds, j, flush=True)
            manifest[ds] = out
    print(
        "SEALED",
        engine.sealed(OUT / "frozen.json", dict(version=v, hashes=manifest)),
        flush=True,
    )


def mark(args):
    ds, c, ph, th, v, h, ref = args
    b = binding(ds, c, ph, th, v)
    f = path(ds, c["id"])
    require(digest(f) == h, "frozen trial")
    data = read(f, b)
    result = []
    for s, a in zip(SEEDS, data["trials"], strict=True):
        row = dict(
            id=c["id"],
            graph=b["graph"],
            seed=s,
            valid=int(data["valid"]),
            changed=int(data["changed"]),
            block=int(data["block"]),
            terms=a["terms"],
            target=ref["optimum"],
        )
        for arm in ARMS:
            w = dict(hit=0, seen=0, prefix=0, decision=None, first=None)
            if data["valid"]:
                paid = t.unpack(a["paid"]["raw" if arm == "late" else arm])
                end = a["end"][arm]
                first = a["prefix"][arm]
                require(len(paid) == 2048 and end in paid, "cost")
                choices = dict(x=end)
                if first is not None:
                    require(first in paid[:1792], "prefix")
                    choices["pre"] = first
                z = observe.outcomes(ref, paid, choices)
                w = dict(
                    hit=z["x"],
                    seen=z["oracle"],
                    prefix=z.get("pre"),
                    decision=end,
                    first=first,
                )
            row[arm] = w
        result.append(row)
    return result


def compare(rows, seeds):
    r = [x for x in rows if x["seed"] in seeds]
    graphs = sorted({x["graph"] for x in r})
    require(
        len(graphs) == 72
        and len(r) == len({(x["graph"], x["seed"]) for x in r}) == 72 * len(seeds),
        "sample",
    )
    out = dict(
        n=len(r),
        valid=sum(x["valid"] for x in r),
        changed=sum(x["changed"] for x in r),
        blocks=sum(x["block"] for x in r),
        terms=sum(x["terms"] for x in r),
        arms={},
        tests={},
    )
    for arm in ARMS:
        out["arms"][arm] = {
            k: sum(x[arm][k] or 0 for x in r) for k in ("hit", "seen", "prefix")
        }
    if seeds == REPEAT:
        for k in MODES:
            d = np.asarray(
                [
                    [x["full"]["hit"] - x[k]["hit"] for x in r if x["graph"] == g]
                    for g in graphs
                ]
            )
            require(d.shape == (72, len(seeds)), "rectangular")
            st = paired([dict(id=i) for i in graphs], d.mean(1))
            out["tests"][k] = dict(
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), **st
            )
    return out


def score():
    v = version()
    man = OUT / "frozen.json"
    lock = load(man)
    require(lock["version"] == v, "code pin")
    groups = {}
    rows = {}
    tests = []
    with ProcessPoolExecutor(3) as pool:
        for ds, items in design().items():
            hashes = lock["hashes"][ds]
            require(hashes.keys() == {q["id"] for q, _, _ in items}, "all outputs")
            path_ref = (t.base.OUT if ds == "new" else graph.OUT) / "references.json"
            meta = t.base.MAN if ds == "new" else graph.LOCK
            require(
                digest(path_ref) == load(meta)["references" if ds == "new" else "refs"],
                "reference pin",
            )
            refs = load(path_ref)
            jobs = [
                (ds, c, p, h, v, hashes[c["id"]], refs[c["id"]]) for c, p, h in items
            ]
            rows[ds] = [x for result in pool.map(mark, jobs) for x in result]
            groups[ds] = dict(
                original=compare(rows[ds], old.SEEDS), repeat=compare(rows[ds], REPEAT)
            )
            tests.extend(groups[ds]["repeat"]["tests"].values())
            print("MARKED", ds, len(rows[ds]), flush=True)
    require(len(tests) == 4, "fixed family")
    holm(tests)
    report = dict(
        version=v,
        seeds=list(SEEDS),
        panels=PINS,
        manifest=digest(man),
        groups=groups,
        rows=engine.sealed(OUT / "rows.json", rows),
    )
    print("REPORT", engine.sealed(OUT / "report.json", report), report["rows"])
    for ds, sub in groups.items():
        print(ds, sub["repeat"]["arms"])
        print(
            ds,
            [
                (k, round(z["delta"], 5), round(z["holm"], 5))
                for k, z in sub["repeat"]["tests"].items()
            ],
        )


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "status":
        print({ds: len(list((OUT / ds).glob("*.json"))) for ds in PINS})
        print(
            "archive",
            (OUT / "frozen.json").is_file(),
            "report",
            (OUT / "report.json").is_file(),
        )
    else:
        with worker_lock(OUT / "worker.lock"):
            dict(replay=replay, score=score)[name]()
