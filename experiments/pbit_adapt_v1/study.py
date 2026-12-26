"""Locked CPU and GPU studies. Inputs omit historical scores and references."""

import sys, os, time, hashlib
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from experiments.confirm_v1.common import (
    OUT as PARENT,
    MAN as OLD,
    SEEDS,
    load,
    save,
    digest,
    worker_lock,
)
from experiments.confirm_v1.score import bits
from experiments.intervention_replay_v1.shared import version
from experiments.decision_audit_v1.run import summarize
from experiments.feedback_routing_v1.score import holm
from experiments.sampler_transfer_v1.search import endpoints
from .sampler import simulate, portfolio, ARMS, seed, key

OUT = PARENT.parent / "E005-1.50-54_pbit_adapt"
MAN = OUT / "manifest.json"
PIN = "fa43af7fb09a5e25050ac4b4bda2ed96ecb2635cf2fb76c0ccd958dfbe910159"
MODES = {
    50: ["sweep", "shared", "independent"],
    51: ["adaptive", "shared", "soft", "cold"],
    52: ["exchange", "shared", "ladder", "pt", "sa"],
}
TESTS = {
    50: ["shared", "independent"],
    51: ["shared", "soft", "cold"],
    52: ["shared", "ladder", "pt", "sa"],
    53: ["shared", "rule", "blind", "swapped", "best_train"],
    54: ["shared", "rule", "blind", "swapped", "best_train", "frozen"],
}


def dest(n):
    return OUT / f"E005-1.{n}"


def code():
    return {
        p.name: digest(p)
        for p in Path(__file__).parent.glob("*.py")
        if not p.name.startswith("test")
    }


def prepare():
    with worker_lock(OUT / "prepare.lock"):
        if MAN.exists():
            print("READY", verify()[0])
            return
        m = load(OLD)
        if digest(OLD) != PIN or digest(PARENT / "cases.json") != m["cases"]:
            raise ValueError("input")
        frozen = {}
        for n in (48, 49):
            d = PARENT / f"E005-1.{n}"
            if (
                digest(d / "report.json")
                != [
                    "8e2b94cb77b014995c216ed068496191edb49367379926850df8f0c92d26b7f8",
                    "5dd522fbe82eb958c7662554b2cd91b0f775792493d58cbc472d719e34ccfea8",
                ][n - 48]
                or digest(d / "frozen.json") != load(d / "report.json")["files"]
            ):
                raise ValueError("locks")
            frozen[n] = iter(load(d / "frozen.json"))
        rows = []
        counts = Counter()
        for c in load(PARENT / "cases.json"):
            group = c["dataset"]
            f = PARENT / "records/compile" / (c["id"] + ".json")
            h = next(frozen[48 if group == "confirm" else 49])
            if digest(f) != h["compile"] or load(f)["manifest"] != PIN:
                raise ValueError(c["id"])
            cell = (c["family"], len(c["variable_names"]))
            if group == "confirm":
                counts[cell] += 1
                group = "dev" if counts[cell] <= 12 else "test"
            rows.append(dict(case=c, split=group, model=load(f)["value"]["model"]))
        dist = Counter(r["split"] for r in rows)
        if dist != {"dev": 288, "test": 912, "shift": 180, "mutag": 139}:
            raise ValueError(dist)
        save(OUT / "inputs.json", rows)
        save(
            MAN,
            dict(
                revision=version(),
                code=code(),
                cases=digest(OUT / "inputs.json"),
                model=m["model"],
                split=dist,
                source=PIN,
            ),
        )
        print("READY", dist, digest(MAN))


def verify():
    m = load(MAN)
    if (
        code() != m["code"]
        or digest(OUT / "inputs.json") != m["cases"]
        or digest(OLD) != PIN
    ):
        raise ValueError("binding")
    return digest(MAN), load(OUT / "inputs.json")


def cpu_one(n, r):
    m = r["model"]
    cid = r["case"]["id"]
    if not m:
        return {k: [None] * 3 for k in MODES[n]}
    out = {k: [] for k in MODES[n]}
    for s in SEEDS:
        for k in out:
            if k in ("pt", "sa"):
                x = endpoints(m, k, cid, s)["repaired"]
            else:
                x = simulate(m, cid, s, k)["x"]
            out[k].append(x)
    return out


def worker(item):
    n, r, b = item
    cid = r["case"]["id"]
    f = dest(n) / "decisions" / (cid + ".json")
    if f.exists():
        if load(f)["manifest"] != b:
            raise ValueError(cid)
        return
    t = time.monotonic()
    if n < 53:
        dec = cpu_one(n, r)
    else:
        dec = [portfolio(r["model"], cid, s) if r["model"] else None for s in SEEDS]
    save(f, dict(manifest=b, dec=dec, seconds=time.monotonic() - t))


def produce(n, b, rows):
    with ProcessPoolExecutor(int(os.getenv("QIHC_WORKERS", "6"))) as pool:
        for i, _ in enumerate(
            pool.map(worker, ((n, r, b) for r in rows), chunksize=3), 1
        ):
            if i % 100 == 0:
                print("SIM", n, i)
    print("SIM DONE", n, len(rows))


def decisions(n, r, b):
    z = load(dest(n) / "decisions" / (r["case"]["id"] + ".json"))
    if z["manifest"] != b:
        raise ValueError("old")
    return z["dec"]


def aggregate(n, groups):
    out = {}
    for label, items in groups.items():
        cases, rows = zip(*items)
        g = summarize(n, cases, rows)
        if label == "test":
            holm([g["contrasts"][k] for k in TESTS[n]])
        out[label] = g
    return out


def report(n, b, rows):
    frozen = []
    for r in rows:
        if r["split"] == "dev":
            continue
        if n < 53:
            d = decisions(n, r, b)
            d["real"] = d.pop(MODES[n][0])
        else:
            z = load(dest(n) / "chosen" / (r["case"]["id"] + ".json"))
            if z["manifest"] != b:
                raise ValueError("chosen")
            d = z["ends"]
        if any(len(a) != 3 for a in d.values()):
            raise ValueError("seed count")
        frozen.append((r["case"], r["split"], d))
    if len(frozen) != 1231:
        raise ValueError("incomplete")
    f = dest(n) / "frozen.json"
    if f.exists() and load(f) != [list(t) for t in frozen]:
        raise ValueError("predictions changed")
    if not f.exists():
        save(f, frozen)
    if digest(PARENT / "references.json") != load(OLD)["references"]:
        raise ValueError("gold")
    refs = load(PARENT / "references.json")
    groups = defaultdict(list)
    evidence = []
    for c, ds, d in frozen:
        ref = refs[c["id"]]
        rec = {k: [bits(ref, x) for x in xs] for k, xs in d.items()}
        evidence.append([c["id"], rec])
        groups[ds].append((c, rec))
        if ds == "test":
            for label in [c["family"], c["stage"]] + (
                ["nonKP"] if c["family"] != "KP" else []
            ):
                groups[label].append((c, rec))
    save(dest(n) / "scores.json", evidence)
    g = aggregate(n, groups)
    rep = dest(n) / "report.json"
    save(
        rep,
        dict(
            experiment=f"E005-1.{n}",
            manifest=b,
            code=load(MAN)["revision"],
            frozen=digest(f),
            scores=digest(dest(n) / "scores.json"),
            groups=g,
            metrics=["hit", "feasible", "unknown"],
        ),
    )
    print("COMPLETE", n, digest(rep), g["test"]["counts"])


def main(n, op):
    b, rows = verify()
    with worker_lock(dest(n) / "job.lock"):
        if op != "score":
            produce(n, b, [r for r in rows if n >= 53 or r["split"] != "dev"])
            if n >= 53:
                from .controller import gpu

                gpu(n, b, rows)
        report(n, b, rows)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        main(int(sys.argv[2]), sys.argv[1])
