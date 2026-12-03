from concurrent.futures import ProcessPoolExecutor
from experiments.sampler_transfer_v1 import run as parent
from experiments.sampler_transfer_v1.search import METHODS, endpoints
from experiments.pbit_dual_v1.report import paired, summarize
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    value_digest,
    worker_lock,
)
from .data import RUN, NEW, path, verify

HIST = ("base", "anchor", "champion", "joint", "fresh")


def one(item):
    c, sha = item
    dest = path("scores", c, "rows")
    if dest.exists():
        return
    inp = parent.file("inputs", c)
    if digest(inp) != sha:
        raise ValueError("Parent reference changed")
    ref = load(inp)["reference"]
    hist = load(parent.file("scored", c))
    cache = dict(hist["scores"])
    arms = {"old_" + a: hist["models"][a] for a in HIST}
    for a in NEW:
        m = load(path("pred", c, a))["model"]
        h = arms[a] = value_digest(m)
        if h in cache:
            continue
        rec = {}
        checked = {}
        for k in METHODS:
            for s in parent.stack.seed_list(c, k):
                ep = (
                    endpoints(m, k, c["id"], s)
                    if m is not None
                    else dict(raw=None, repaired=None)
                )
                for p in parent.POLICIES:
                    x = ep[p]
                    key = tuple(x) if x is not None else None
                    if key not in checked:
                        try:
                            r = parent.evaluate(
                                c["dataset"] == "dcp", ref, ref["ref"], dict(x=x)
                            )
                        except RuntimeError as exc:
                            if "Reference check inconclusive:" not in str(exc):
                                raise
                            r = dict(
                                hit=False,
                                feasible=False,
                                gap=None,
                                status="reference_unknown",
                            )
                        checked[key] = dict(
                            hit=r["hit"],
                            feasible=r["feasible"],
                            gap=r["gap"],
                            status=r["status"],
                            valid=m is not None,
                            reference_proven=r.get("reference_proven", True),
                        )
                    rec[f"{k}/{p}/{s}"] = dict(checked[key], x=x)
        cache[h] = rec
    save(dest, dict(arms=arms, records={h: cache[h] for h in set(arms.values())}))


def finish():
    m = verify()
    with worker_lock(RUN / "score.lock"):
        cases = load(RUN / "cases.json")
        old = load(parent.RUN / "manifest.json")
        if not all((RUN / "done" / (str(i) + ".json")).exists() for i in range(4)):
            raise ValueError("Inference shards incomplete")
        with ProcessPoolExecutor(max_workers=4) as pool:
            for i, _ in enumerate(
                pool.map(
                    one,
                    [
                        (
                            c,
                            old["files"][
                                str(parent.file("inputs", c).relative_to(parent.RUN))
                            ],
                        )
                        for c in cases
                    ],
                ),
                1,
            ):
                if i % 100 == 0:
                    print("scored", i, flush=True)
        data = [(c, load(path("scores", c, "rows"))) for c in cases]
        groups = {}
        for g in ("nlco780", "dcp210", "dcp159"):
            subset = [
                (c, r)
                for c, r in data
                if (
                    c["dataset"] == "nlco"
                    if g == "nlco780"
                    else c["dataset"] == "dcp" and (g == "dcp210" or c["main"])
                )
            ]
            groups[g] = {}
            for k in METHODS:
                for p in parent.POLICIES:
                    rows = [
                        (
                            c,
                            {
                                a: {
                                    s: r["records"][h][f"{k}/{p}/{s}"]
                                    for s in parent.stack.seed_list(c, k)
                                }
                                for a, h in r["arms"].items()
                            },
                        )
                        for c, r in subset
                    ]
                    metrics = {}
                    for a in rows[0][1]:
                        series = [rs[a] for c, rs in rows]
                        stat = summarize(series, len(series), len(series[0]))
                        metrics[a] = {
                            key: stat[key]
                            for key in (
                                "hits",
                                "valid",
                                "feasible",
                                "mean_gap",
                                "gap_cases",
                                "mean_hit",
                                "repeats_completed",
                            )
                        }
                        metrics[a]["unknown"] = sum(
                            rs[17].get("unknown", False)
                            or rs[17]["status"] == "reference_unknown"
                            for rs in series
                        )
                    contrasts = [
                        ("joint", "old_champion"),
                        ("joint", "old_joint"),
                        ("joint", "old_fresh"),
                        ("joint", "model"),
                        ("feedback", "old_anchor"),
                        ("model", "old_anchor"),
                        ("joint", "feedback"),
                    ]
                    groups[g][k + "/" + p] = dict(
                        arms=metrics,
                        paired={a + "-" + b: paired(rows, a, b) for a, b in contrasts},
                    )
        save(
            RUN / "report.json",
            dict(
                experiment="E005-1.25",
                code=m["code"],
                complete=True,
                cases=len(cases),
                groups=groups,
                training=m["counts"],
            ),
        )
        print("COMPLETE", RUN / "report.json", flush=True)
