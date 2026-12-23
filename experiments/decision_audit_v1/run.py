"""Four bounded CPU replays, shared inputs and independent locks."""

import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
from qihc.experiment_runtime.storage import (
    load,
    save,
    digest,
    worker_lock,
    value_digest,
)
from experiments.intervention_replay_v1.shared import RESULTS, version
from experiments.paper_v1.score import inputs, parent, evaluate_one, paired
from experiments.feedback_routing_v1 import study as h
from experiments.feedback_routing_v1.score import holm
from experiments.local_probes_v1 import study as p
from .policies import agreement, vote, restrict, staged

OUT = RESULTS / "E005-1.42-45_decision_audit"
PLAN = OUT / "manifest.json"
BIND = [
    "329f404c8b2a046a58c7a57a3c63c01090d80092de2b2d70bedd154ed9394f3c",
    "6ddf06e5e04589755693eb78eb011026951be8d97ce5f927366575e0bd28f35b",
]
REPORTS = [
    "823e2c853c2944d76068a64ea3305efd4471427847dc9b6180ce726a49c2910d",
    "2649e55b637cdd0c994d0836223c3f8fa51ee1cada979e1222f7971b9d61d0b6",
    "e0b69d8051227e000624a1653f653de2c5904d6b27255a2c21d4fc0d4784b2ec",
    "d47225b000c7807eea17050088f81e29a30ce1f0e83f0f84f1864b45e8c07c22",
]
SEEDS = (17, 29, 43)
TESTS = {
    42: ["base", "text", "swapped", "trained"],
    43: ["base", "reverse", "judge"],
    44: ["fixed", "split", "coin", "flip"],
    45: ["fixed", "cycle", "rule", "blind", "swapped", "local"],
}


def code():
    return {
        f.name: digest(f)
        for f in Path(__file__).parent.glob("*.py")
        if not f.name.startswith("test")
    }


def history(r):
    c = r["case"]

    def get(f):
        return load(f)

    f = h.old.path("predictions", c)
    g = h.old.path("scores", c)
    prev = get(g)
    if digest(f) != prev["prediction"] or get(f)["manifest"] != h.PARENT:
        raise ValueError("136")
    v = get(h.path("scores", r))
    for k in ["route", "feedback"]:
        if (
            digest(h.path(k, r)) != v["binding"][k]
            or get(h.path(k, r))["manifest"] != BIND[0]
        ):
            raise ValueError("138")
    z = get(p.path(40, "scores", r))
    w = get(p.path(41, "scores", r))
    for n, t in [(40, z), (41, w)]:
        if (
            digest(p.path(n, "predictions", r)) != t["prediction"]
            or get(p.path(n, "predictions", r))["manifest"] != BIND[1]
        ):
            raise ValueError("140/141")
    models = []
    if r["proposal"]:
        file = parent.file("inputs", c)
        if digest(file) != inputs()[str(file.relative_to(parent.RUN))]:
            raise ValueError("123")
        models = list(get(file)["models"].values())
    dec = dict(
        frozen=get(f)["feedback"]["actions"],
        trained=get(h.path("feedback", r))["result"]["actions"],
        models=models,
        route=get(h.path("route", r))["result"],
        trial=get(p.path(41, "predictions", r))["result"],
    )
    labels = dict(
        original=prev["scores"],
        routes=v["scores"],
        patch=z["scores"],
        pilot=w["scores"],
    )
    return dec, labels


def verify():
    m = load(PLAN)
    if code() != m["code"] or digest(p.PLAN) != BIND[1] or digest(h.PLAN) != BIND[0]:
        raise ValueError("revision")
    if digest(OUT / "signals.json") != m["signals"]:
        raise ValueError("signals")
    return m, p.verify()[1]


def prepare():
    with worker_lock(OUT / "prepare.lock"):
        if PLAN.exists():
            print("READY", verify()[0]["revision"])
            return
        if [digest(h.PLAN), digest(p.PLAN)] != BIND:
            raise ValueError("manifests")
        _, rows = p.verify()
        if len({r["case"]["id"] for r in rows}) != len(rows) or len(rows) != 990:
            raise ValueError("cohort")
        reports = [
            (h.OUT if n < 40 else p.OUT) / f"E005-1.{n}/report.json"
            for n in range(38, 42)
        ]
        if [digest(f) for f in reports] != REPORTS:
            raise ValueError("reports")
        inputs()
        with ThreadPoolExecutor(8) as pool:
            signals, labels = zip(*pool.map(history, rows))
        save(OUT / "signals.json", signals)
        save(OUT / "labels.json", labels)
        save(
            PLAN,
            dict(
                revision=version(),
                code=code(),
                parents=BIND,
                reports=REPORTS,
                signals=digest(OUT / "signals.json"),
                labels=digest(OUT / "labels.json"),
            ),
        )
        print("READY", len(rows), digest(PLAN))


def decide(item):
    n, r, x = item
    if n == 42:
        return agreement(x["frozen"], x["trained"])
    if n == 43:
        return vote(r, x["models"])
    if n == 44:
        return [restrict(x["route"].get(str(s)), r["case"]["id"], s) for s in SEEDS]
    if n == 45:
        return [staged(r, s, x["trial"].get(str(s))) for s in SEEDS]
    raise ValueError(n)


def score(item):
    n, c, d, y = item
    if n == 42:
        v = y["original"]

        def pick(k):
            return v["alternate"] if d[k] else v["base"]

        return dict(
            real=pick("witness"),
            text=pick("text"),
            swapped=pick("swapped"),
            base=v["base"],
            trained=y["routes"]["witness"],
            frozen=v["witness"],
        )
    if n == 43:
        v = y["patch"]

        def pick(k):
            return v["always_patch"] if d[k] else v["base"]

        return dict(
            real=pick("use"),
            reverse=pick("reverse"),
            base=v["base"],
            judge=v["real"],
            always_patch=v["always_patch"],
        )
    if n == 44:
        v = y["routes"]

        def pick(k):
            return [v[a[k]][j] for j, a in enumerate(d)]

        return dict(
            real=pick("select"),
            flip=pick("flip"),
            coin=pick("coin"),
            fixed=v["fixed"],
            split=v["split"],
            unrestricted=v["llm"],
        )
    v = y["pilot"]
    out = dict(fixed=v["fixed"], cycle=v["cycle"], single=v["real"])
    if any(d):
        ip = parent.file("inputs", c)
        if digest(ip) != inputs()[str(ip.relative_to(parent.RUN))]:
            raise ValueError("reference")
        ref = load(ip)["reference"]
    memo = {}

    def bits(x):
        k = tuple(x)
        if k not in memo:
            z = evaluate_one(c, ref, dict(x=x, status="evaluated"))
            memo[k] = [
                int(z["hit"]),
                int(z["feasible"]),
                int(z.get("status") == "reference_unknown"),
            ]
        return memo[k]

    for k in ("real", "rule", "blind", "swapped", "random", "local"):
        out[k] = [bits(a[k]) if a else v["fixed"][j] for j, a in enumerate(d)]
    return out


def summarize(n, cases, rows):
    arrays = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    tests = {}
    for k, v in arrays.items():
        if v.shape != (len(rows), 3, 3):
            raise ValueError("shape")
        if k == "real":
            continue
        diff = arrays["real"][:, :, 0] - v[:, :, 0]
        tests[k] = dict(
            paired(cases, diff.mean(1)),
            wins=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
        )
    return dict(
        cases=len(rows),
        counts={k: a.sum(axis=(0, 1)).tolist() for k, a in arrays.items()},
        contrasts=tests,
    )


def run(n):
    dst = OUT / f"E005-1.{n}"
    with worker_lock(dst / "run.lock"):
        m, rows = verify()
        binding = digest(PLAN)
        results = dst / "decisions.json"
        print("START", n, binding)
        inputs()
        with ProcessPoolExecutor(4) as pool:
            if not results.exists():
                signals = load(OUT / "signals.json")
                dec = []
                for i, z in enumerate(
                    pool.map(
                        decide,
                        ((n, r, s) for r, s in zip(rows, signals, strict=True)),
                        chunksize=5,
                    ),
                    1,
                ):
                    dec.append(z)
                    if i % 200 == 0:
                        print("decided", i)
                save(results, dict(manifest=binding, decisions=dec))
            frozen = load(results)
            if frozen["manifest"] != binding:
                raise ValueError("binding")
            if digest(OUT / "labels.json") != m["labels"]:
                raise ValueError("labels")
            labels = load(OUT / "labels.json")
            cases = [r["case"] for r in rows]
            scores = list(
                pool.map(
                    score,
                    (
                        (n, c, d, y)
                        for c, d, y in zip(
                            cases, frozen["decisions"], labels, strict=True
                        )
                    ),
                    chunksize=5,
                )
            )
        save(dst / "scores.json", dict(decision_hash=digest(results), scores=scores))
        groups = {}
        for ds, target in [
            ("nlco", 872 if n < 44 else 839),
            ("dcp", 29 if n < 44 else 26),
        ]:
            cc, ss = zip(
                *[
                    (c, v)
                    for c, v in zip(cases, scores, strict=True)
                    if c["dataset"] == ds
                ]
            )
            groups[ds] = g = summarize(n, cc, ss)
            if g["counts"]["base" if n < 44 else "fixed"][0] != target:
                raise ValueError("baseline")
        holm([groups["nlco"]["contrasts"][k] for k in TESTS[n]])
        save(
            dst / "report.json",
            dict(
                experiment=f"E005-1.{n}",
                code=m["revision"],
                manifest=binding,
                score_hash=digest(dst / "scores.json"),
                cases=len(rows),
                groups=groups,
                metrics=["hit", "feasible", "unknown"],
            ),
        )
        print("COMPLETE", n, digest(dst / "report.json"))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]))
    else:
        raise ValueError("mode")
