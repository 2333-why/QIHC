"""Terminal replay, paired bootstrap by problem (NLCO) or template (DCP)."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
import numpy as np
from experiments.local_edits_v1 import data as old
from experiments.sampler_transfer_v1 import run as parent
from experiments.sampler_transfer_v1.search import METHODS, endpoints
from experiments.pbit_stack_v1.cpu import native, evaluate
from experiments.feedback_active_v3.runtime import seed_for
from experiments.witness_verifier_v1 import common as witness
from experiments.dcp_transfer_v1 import common as transfer
from qihc.experiment_runtime.storage import (
    load,
    save,
    digest,
    value_digest,
    worker_lock,
)
from .common import BASE, MAN, SEEDS, ARMS, pred, run, lock

TERMS = (*METHODS, "scip")


def seeds(k):
    return (17,) if k == "scip" else SEEDS


def evaluate_one(c, ref, ep):
    try:
        return evaluate(c["dataset"] == "dcp", ref, ref["ref"], ep)
    except RuntimeError as exc:
        if "Reference check inconclusive:" not in str(exc):
            raise
        return dict(
            hit=False,
            feasible=False,
            gap=None,
            status="reference_unknown",
            reference_proven=False,
        )


@lru_cache(None)
def inputs():
    return load(parent.RUN / "manifest.json")["files"]


def one(item):
    n, c = item
    out = run(n) / "cases" / (c["id"] + ".json")
    if out.exists():
        return
    ip = parent.file("inputs", c)
    if digest(ip) != inputs()[str(ip.relative_to(parent.RUN))]:
        raise ValueError("Changed reference")
    data = load(ip)
    ref = data["reference"]
    memo = BASE / "scores" / (c["id"] + ".json")
    with lock(memo.with_suffix(".lock")):
        if memo.exists():
            cache = load(memo)
        else:
            cache = {}
            for tag, rows in (
                ("1.23", load(parent.file("scored", c))["scores"]),
                ("1.25", load(old.path("scores", c, "rows"))["records"]),
            ):
                for h, rec in rows.items():
                    for k, v in rec.items():
                        if "/repaired/" in k:
                            cache.setdefault(h, {}).setdefault(
                                k.replace("/repaired/", "/"), dict(v, source=tag)
                            )
            hist = load(transfer.path("historical", c, "rows"))
            for a, h in load(transfer.path("historical", c, "fingerprints")).items():
                if a + "__scip__17" in hist:
                    cache.setdefault(h, {})["scip/17"] = dict(
                        hist[a + "__scip__17"], source="1.20"
                    )
            for a, r in zip(
                ("champion", "fresh"),
                load(witness.path("scored", c))["metrics"]["scip_17"],
                strict=True,
            ):
                cache.setdefault(value_digest(data["models"][a]), {})["scip/17"] = dict(
                    r, source="1.21"
                )
        arms = {}
        for code, a in ARMS[n].items():
            file = pred(a, c)
            p = load(file)
            model = p["model"]
            h = value_digest(model)
            rows = cache.setdefault(h, {})
            for k in TERMS:
                for s in seeds(k):
                    key = f"{k}/{s}"
                    if key in rows:
                        continue
                    if model is None:
                        ep = dict(x=None, status="input_invalid")
                    elif k == "scip":
                        dest = BASE / "scip" / c["id"] / (h + ".json")
                        dcp = c["dataset"] == "dcp"
                        ep = native(
                            file,
                            dest,
                            k,
                            s if dcp else seed_for(c["id"], "terminal"),
                            traced=not dcp,
                        )
                    else:
                        r = endpoints(model, k, c["id"], s)
                        ep = dict(
                            x=r["repaired"],
                            status="budget_end",
                            seconds=r["full_seconds"] + r["polish_seconds"],
                        )
                    rows[key] = dict(
                        evaluate_one(c, ref, ep),
                        x=ep.get("x"),
                        valid=model is not None,
                        source=n,
                    )
            arms[code] = dict(
                hash=h,
                valid=model is not None,
                action=p.get("action"),
                file=str(file),
                sha=digest(file),
            )
        save(memo, cache)
        save(out, arms)


def paired(cases, diff):
    groups = defaultdict(list)
    for c, x in zip(cases, diff, strict=True):
        groups[c.get("template") or c["id"]].append(float(x))
    sums = np.array([sum(g) for g in groups.values()])
    lengths = np.array([len(g) for g in groups.values()])
    rng = np.random.default_rng(17)
    boot = []
    for _ in range(50):
        j = rng.integers(len(groups), size=(100, len(groups)))
        boot.extend(sums[j].sum(1) / lengths[j].sum(1))
    # Paired cluster sign permutation, two sided.
    total = abs(sums.sum())
    exceed = 0
    for _ in range(50):
        signs = rng.integers(2, size=(100, len(sums))) * 2 - 1
        exceed += int((np.abs(signs @ sums) >= total - 1e-10).sum())
    return dict(
        delta=float(np.mean(diff)),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        p=(exceed + 1) / 5001,
        improved=int((diff > 0).sum()),
        worse=int((diff < 0).sum()),
    )


def report(n, cases):
    by = defaultdict(list)
    reused = Counter()
    for c in cases:
        arms = load(run(n) / "cases" / (c["id"] + ".json"))
        memo = load(BASE / "scores" / (c["id"] + ".json"))
        rows = {}
        for a in ARMS[n]:
            p = arms[a]
            if digest(pred(ARMS[n][a], c)) != p["sha"]:
                raise ValueError("Prediction changed")
            for k in TERMS:
                rec = [memo[p["hash"]][f"{k}/{s}"] for s in seeds(k)]
                reused.update(r["source"] for r in rec)
                rows[a, k] = [
                    float(np.mean([r[q] for r in rec])) for q in ("hit", "feasible")
                ] + [float(p["valid"]), int(rec[0]["hit"])]
        by[c["dataset"]].append((c, rows))
        if c["dataset"] == "nlco":
            by["nlco_" + c["stage"]].append((c, rows))
        elif c["main"]:
            by["dcp_main"].append((c, rows))
    comparisons = {
        "128": [("M10", b) for b in ("M05", "M08", "M09")],
        "129": [("F12", b) for b in ("F05", "F06", "F07", "F13")],
        "130": [("T09", b) for b in ("T02", "T06", "T07", "T08")]
        + [("source_pbit", "source_" + b) for b in ("sa", "pt", "uniform")],
    }[n]
    result = {}
    tests = []
    for ds, batch in by.items():
        result[ds] = {}
        for k in TERMS:
            vals = {a: np.array([r[a, k] for _, r in batch]) for a in ARMS[n]}
            metrics = {
                a: dict(
                    hit=float(v[:, 0].mean()),
                    feasible=float(v[:, 1].mean()),
                    valid=float(v[:, 2].mean()),
                    hits17=int(v[:, 3].sum()),
                )
                for a, v in vals.items()
            }
            comp = {}
            if ds in ("nlco", "dcp"):
                for a, b in comparisons:
                    change = paired(
                        [c for c, _ in batch], vals[a][:, 0] - vals[b][:, 0]
                    )
                    delta = vals[a][:, 3] - vals[b][:, 3]
                    change.update(
                        gained17=int((delta > 0).sum()), lost17=int((delta < 0).sum())
                    )
                    comp[a + "-" + b] = change
                    if k == "pt":
                        tests.append(change)
            result[ds][k] = dict(count=len(batch), metrics=metrics, contrasts=comp)
    adjusted = 0.0
    for i, test in enumerate(sorted(tests, key=lambda t: t["p"])):
        adjusted = max(adjusted, min(1.0, test["p"] * (len(tests) - i)))
        test["holm_primary"] = adjusted
    if sum(reused.values()) != 990 * 10 * len(ARMS[n]):
        raise ValueError("Missing records")
    save(
        run(n) / "report.json",
        dict(arms=ARMS[n], manifest=digest(MAN), sources=reused, results=result),
    )
    print(n, "COMPLETE", reused, flush=True)


def finish(n):
    cases = load(BASE / "cases.json")
    with worker_lock(run(n) / "score.lock"):
        with ProcessPoolExecutor(
            max_workers=int(os.getenv("QIHC_CPU_WORKERS", "12"))
        ) as pool:
            for i, _ in enumerate(pool.map(one, [(n, c) for c in cases]), 1):
                if i % 50 == 0:
                    print(n, "scored", i, flush=True)
        report(n, cases)
