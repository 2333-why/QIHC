"""Link the held-out writer decisions to the computational workloads by equality of inputs."""

import argparse
from collections import defaultdict
import csv
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

from experiments.chain_scale_v1 import study as timed
from experiments.chain_scale_v1 import report as paired
from experiments.cut_profile_v1 import engine, pilot
from experiments.paper_evidence_v1.questions import fields, payload_of
from experiments.paper_evidence_v1.feedback import corrected
from qihc.experiment_runtime.storage import load, digest, worker_lock, value_digest
from . import certificate as cc, signed
from .certificate import need

ID = "E005-1.146"
ROOT = timed.base.BASE / "results/E005-1.146_witness"
PAPER = pilot.CHAIN / "pbit_chain.zip"
PLAN = ROOT / "plan.json"
SEAL = ROOT / "frozen.json"
WRITERS = ("fresh", "sft", "replay", "equal")
TESTS = ("training", "augmentation", "weighting", "reduction", "baseline", "matched")
TAGS = tuple(
    (t, m) for t in WRITERS for m in (timed.ARMS if t == "fresh" else ("heat3",))
)
SEEDS = timed.SEEDS
SCALES = timed.SCALES


def source():
    report = load(pilot.CHAIN / "report.json")
    need(report["freeze"] == digest(pilot.CHAIN / "tracks/frozen.json"), "writer seal")
    gs = timed.templates()
    with ZipFile(PAPER) as z:

        def read(stem):
            return csv.DictReader(StringIO(z.read(stem + ".csv").decode("utf-8")))

        data = {r["graph"]: r for r in read("graphs")}
        need(set(data) == set(gs), "graph set")
        programs = defaultdict(dict)
        for row in read("programs"):
            name, t = row["graph"], row["writer"]
            need(name in gs and t not in programs[name], "prediction identity")
            if t == "compiler":
                continue
            need(t in WRITERS, "known model")
            g = gs[name]
            text = data[name]["question"]
            need(payload_of(text)["undirected edges"] == g["edges"], "true input")
            draft = fields(json.loads(row["program"])) if int(row["usable"]) else None
            if draft is not None:
                need(
                    draft[0] == [(f"x{i}", 0, 1) for i in range(g["n"])], "coordinates"
                )
            _, repair = corrected(text, draft)
            a, b = cc.reward(draft), cc.reward(repair)
            weights = cc.normalized(b)
            if int(row["exact"]):
                need(weights == [[i, j, 1] for i, j in g["edges"]], "equality")
            programs[name][t] = dict(raw=a, fixed=b, weights=weights)
    need(all(set(programs[name]) == set(WRITERS) for name in gs), "complete writers")
    return gs, programs


def route(weights, reference):
    if weights is None:
        return "invalid"
    if not weights:
        return "constant"
    if weights == reference:
        return "original"
    return value_digest(weights)


def routes(g, programs):
    ref = [[i, j, 1] for i, j in g["edges"]]
    labels = {t: route(programs[t]["weights"], ref) for t in WRITERS}
    extra = {}
    for tag, m in TAGS:
        key = labels[tag]
        if len(key) == 64:
            row = extra.setdefault(
                key, dict(edges=programs[tag]["weights"], methods=[])
            )
            need(row["edges"] == programs[tag]["weights"], "allocation key")
            if m not in row["methods"]:
                row["methods"].append(m)
    return dict(labels=labels, unique=extra)


def settings():
    return dict(
        id=ID,
        code=digest(Path(__file__)),
        cert=digest(Path(cc.__file__)),
        keys=[list(x) for x in TAGS],
        seeds=list(SEEDS),
        scales=list(SCALES),
        hypotheses=list(TESTS),
        seed=146,
        budget=timed.CAP,
        kernel=engine.build.check(),
        signed_kernel=signed.check(),
    )


def prepare():
    with worker_lock(ROOT / "prepare.lock"):
        p, gs, h, hashes = paired.checked_plan()
        other, programs = source()
        need(gs == other and h == paired.PIN and len(hashes) == 20736, "inputs")
        routing = {name: routes(g, programs[name]) for name, g in gs.items()}
        n = sum(
            len(x["methods"]) for r in routing.values() for x in r["unique"].values()
        )
        plan = dict(
            settings(),
            routes=routing,
            writers=digest(PAPER),
            prior=digest(timed.FROZEN),
            previous=h,
            additional=n * len(SEEDS) * len(SCALES),
            cores=p["cores"],
        )
        print("PLAN", timed.base.seal(PLAN, plan), "new runs", plan["additional"])


def state():
    plan = load(PLAN)
    need(
        all(plan[k] == v for k, v in settings().items())
        and plan["previous"] == digest(timed.PLAN) == paired.PIN
        and plan["prior"] == digest(timed.FROZEN)
        and plan["writers"] == digest(PAPER),
        "inputs",
    )
    return plan, load(timed.PLAN), digest(PLAN)


def jobs(plan, previous, j):
    for name, k in timed.items(previous, j):
        for key, spec in plan["routes"][name]["unique"].items():
            yield name, k, key, spec


def path(name, k, z, key, m):
    return ROOT / "runs" / name / f"{k}-{z}-{key}-{m}.json"


def run(j):
    with worker_lock(ROOT / f"worker-{j}.lock"):
        p, prior, h = state()
        check = timed.setup(p["cores"][j])
        signed.library()
        before = dict(prior["environment"])
        for env in (check, before):
            env.pop("head")
        need(check == before, "machine or kernel")
        gs = timed.templates()
        hashes = {}
        for name, k, key, spec in jobs(p, prior, j):
            n = gs[name]["n"] * k
            e = timed.instantiate(name, gs[name]["n"], spec["edges"], k)
            for seed, m in timed.tasks(name, k):
                if m not in spec["methods"]:
                    continue
                f = path(name, k, seed, key, m)
                rel = f.relative_to(ROOT).as_posix()
                nonce = value_digest([h, rel, j])
                hashes[rel] = signed.record(
                    timed, prior, f, nonce, n, e, timed.seed_for(name, k, seed), m
                )
            print(timed.base.stamp(), j, len(hashes), flush=True)
        print(
            "DONE",
            timed.base.seal(ROOT / f"done-{j}.json", dict(plan=h, hashes=hashes)),
        )


def seal():
    with worker_lock(ROOT / "seal.lock"):
        p, prior, h = state()
        all_runs = {}
        for j in range(len(p["cores"])):
            done = load(ROOT / f"done-{j}.json")
            need(done["plan"] == h, "worker binding")
            hashes = done["hashes"]
            count = 0
            for name, k, key, spec in jobs(p, prior, j):
                for seed in SEEDS:
                    for m in spec["methods"]:
                        f = path(name, k, seed, key, m)
                        rel = f.relative_to(ROOT).as_posix()
                        need(
                            rel not in all_runs and digest(f) == hashes[rel],
                            "additional return",
                        )
                        all_runs[rel] = hashes[rel]
                        count += 1
            need(count == len(hashes), "worker scope")
        need(len(all_runs) == p["additional"], "missing return")
        print("SEALED", timed.base.seal(SEAL, dict(plan=h, hashes=all_runs)))


def check_witness(g, programs):
    result = {}
    for k, a in (
        ("draft", programs["fresh"]["raw"]),
        ("sft", programs["sft"]["fixed"]),
    ):
        u = cc.propose(a, g["edges"])
        cc.independent(a, g["edges"], u)
        result[k] = u
    changes = {}
    for t in WRITERS:
        a, b = programs[t]["raw"], programs[t]["fixed"]
        pre, post = cc.cubic(a), cc.cubic(b)
        if cc.normalized(b) is not None:
            need(not any(post.values()), "cubic survives")
        changes[t] = dict(before=pre, after=post)
    return dict(bounds=result, changes=changes)


def certificates():
    with worker_lock(ROOT / "star.lock"):
        p, _, h = state()
        gs, programs = source()
        hashes = {}
        for i, (name, g) in enumerate(gs.items()):
            f = ROOT / "stars" / (name + ".json")
            if f.exists():
                r = load(f)
                need(
                    r["header"] == h and value_digest(r["result"]) == r["hash"], "cache"
                )
            else:
                result = check_witness(g, programs[name])
                timed.base.seal(
                    f, dict(header=h, result=result, hash=value_digest(result))
                )
            hashes[name] = digest(f)
            if (i + 1) % 48 == 0:
                print("STAR", i + 1, flush=True)
        print(
            "CERTIFIED",
            timed.base.seal(ROOT / "certificates.json", dict(plan=h, hashes=hashes)),
        )


def status():
    p, _, _ = state()
    print(
        "runs",
        len(list((ROOT / "runs").glob("*/*.json"))),
        p["additional"],
        "witnesses",
        len(list((ROOT / "stars").glob("*.json"))),
        "frozen",
        SEAL.is_file(),
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "action", choices=["prepare", "run", "seal", "status", "certificates"]
    )
    arg.add_argument("--shard", type=int)
    opt = arg.parse_args()
    if opt.action == "run":
        run(opt.shard)
    else:
        {
            "prepare": prepare,
            "seal": seal,
            "status": status,
            "certificates": certificates,
        }[opt.action]()
