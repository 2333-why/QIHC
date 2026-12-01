"""E005-1.23 matched samplers on frozen LLM outputs; CPU only."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import subprocess

from experiments.dcp_external_v2 import common as external
from experiments.dcp_transfer_v1 import common as transfer
from experiments.pbit_dual_v1.report import paired, summarize
from experiments.pbit_stack_v1 import common as stack
from experiments.pbit_stack_v1.cpu import evaluate
from experiments.witness_verifier_v1 import common as witness
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    value_digest,
    worker_lock,
)
from qihc.generic.bounded import validate
from .search import BUDGET, CHAINS, METHODS, RESERVE, endpoints

RUN = Path(
    os.getenv("QIHC_SAMPLER_RUN", external.BASE / "results/E005-1.23_sampler_transfer")
)
ARMS = ("base", "anchor", "champion", "mixed", "joint", "fresh")
POLICIES = ("raw", "repaired")
PLAN = dict(
    arms=ARMS,
    policies=POLICIES,
    methods=METHODS,
    budget=BUDGET,
    reserve=RESERVE,
    chains=CHAINS,
)


def file(kind, c):
    return RUN / kind / c["dataset"] / (c["id"] + ".json")


def code():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=external.ROOT, text=True
    ).strip()


def prepare():
    target = RUN / "manifest.json"
    if target.exists():
        manifest()
        return
    cases_path = witness.RUN / "cases.json"
    parent_manifest = load(witness.RUN / "manifest.json")
    if digest(cases_path) != parent_manifest["files"][str(cases_path)]:
        raise ValueError("Parent cohort changed")
    cohort = load(cases_path)
    if (
        Counter(c["dataset"] for c in cohort) != {"nlco": 780, "dcp": 210}
        or sum(bool(c.get("main")) for c in cohort if c["dataset"] == "dcp") != 159
        or len({(c["dataset"], c["id"]) for c in cohort}) != len(cohort)
    ):
        raise ValueError("Unexpected test cohort")
    files = {}
    for c in cohort:
        base = (
            external.path("predictions", "base", c["id"])
            if c["dataset"] == "dcp"
            else stack.path("predictions", c, "base")
        )
        models = dict(
            base=load(base)["model"],
            anchor=load(transfer.path("inputs", c, "anchor"))["model"],
            champion=load(witness.path("incumbent", c)),
            fresh=load(witness.path("candidate", c))["model"],
        )
        for arm in ("mixed", "joint"):
            models[arm] = load(transfer.path("predictions", c, arm))["model"]
        fingerprints = load(transfer.path("historical", c, "fingerprints"))
        for arm in ("anchor", "champion"):
            if value_digest(models[arm]) != fingerprints[arm]:
                raise ValueError(f"Changed {arm} model: {c['id']}")
        for model in models.values():
            if model is not None:
                validate(model)
        ref = witness.path("reference", c)
        if digest(ref) != parent_manifest["files"][str(ref)]:
            raise ValueError(f"Changed reference: {c['id']}")
        inp = file("inputs", c)
        save(inp, dict(models=models, reference=load(ref)))
        files[str(inp.relative_to(RUN))] = digest(inp)
    save(
        target,
        dict(experiment="E005-1.23", code=code(), plan=PLAN, cases=cohort, files=files),
    )
    print("Prepared", len(cohort), flush=True)


def manifest():
    m = load(RUN / "manifest.json")
    if m["code"] != code() or value_digest(m["plan"]) != value_digest(PLAN):
        raise ValueError("Resume from the prepared commit and configuration")
    return m


def run_case(task):
    c, sha = task
    target = file("scored", c)
    if target.exists():
        return
    inp = file("inputs", c)
    if digest(inp) != sha:
        raise ValueError(f"Changed frozen input: {inp}")
    data = load(inp)
    reference = data["reference"]
    cache = {}

    def score(x):
        key = tuple(x) if x is not None else None
        if key not in cache:
            try:
                result = evaluate(
                    c["dataset"] == "dcp", reference, reference["ref"], {"x": x}
                )
                cache[key] = {
                    k: result[k] for k in ("hit", "feasible", "gap", "status")
                }
                cache[key]["reference_proven"] = result.get("reference_proven", True)
            except RuntimeError as exc:
                if "Reference check inconclusive:" not in str(exc):
                    raise
                cache[key] = dict(
                    hit=False,
                    feasible=False,
                    gap=None,
                    unknown=True,
                    status="reference_unknown",
                )
        return cache[key]

    unique = {}
    arm_keys = {}
    for arm, model in data["models"].items():
        key = value_digest(model)
        arm_keys[arm] = key
        if key in unique:
            continue
        records = {}
        for method in METHODS:
            for s in stack.seed_list(c, method):
                result = (
                    endpoints(model, method, c["id"], s)
                    if model is not None
                    else dict(raw=None, repaired=None, prefix=None, evaluations=0)
                )
                for policy in (*POLICIES, "prefix"):
                    x = result[policy]
                    records[f"{method}/{policy}/{s}"] = dict(
                        score(x), valid=model is not None, x=x
                    )
                records[f"{method}/cost/{s}"] = {
                    k: v for k, v in result.items() if k not in (*POLICIES, "prefix")
                }
        unique[key] = records
    save(target, dict(models=arm_keys, scores=unique))


def report(m):
    cases = m["cases"]
    complete = [
        (c, load(file("scored", c))) for c in cases if file("scored", c).exists()
    ]
    print(f"Scored {len(complete)}/{len(cases)}", flush=True)
    if len(complete) != len(cases):
        return
    groups = {}
    for group in ("nlco780", "dcp210", "dcp159"):
        items = [
            (c, r)
            for c, r in complete
            if (
                c["dataset"] == "nlco"
                if group == "nlco780"
                else c["dataset"] == "dcp" and (group == "dcp210" or c["main"])
            )
        ]
        groups[group] = {}
        for method in METHODS:
            subset = []
            for c, r in items:
                rows = {}
                for arm, key in r["models"].items():
                    for policy in POLICIES:
                        rows[arm + "/" + policy] = {
                            s: r["scores"][key][f"{method}/{policy}/{s}"]
                            for s in stack.seed_list(c, method)
                        }
                subset.append((c, rows))
            configs = {}
            for name in subset[0][1]:
                rows = [r[name] for c, r in subset]
                summary = summarize(rows, len(rows), len(rows[0]))
                configs[name] = {
                    k: summary[k]
                    for k in (
                        "hits",
                        "valid",
                        "feasible",
                        "mean_gap",
                        "gap_cases",
                        "mean_hit",
                        "repeats_completed",
                    )
                }
                configs[name]["unknown_primary"] = sum(
                    bool(r[17].get("unknown")) for r in rows
                )
            pairs = [(arm + "/repaired", arm + "/raw") for arm in ARMS]
            for a, b in (
                ("anchor", "base"),
                ("champion", "anchor"),
                ("mixed", "anchor"),
                ("joint", "mixed"),
                ("joint", "base"),
                ("fresh", "champion"),
                ("champion", "base"),
            ):
                pairs.extend((a + "/" + p, b + "/" + p) for p in POLICIES)
            groups[group][method] = dict(
                configs=configs,
                comparisons={a + " - " + b: paired(subset, a, b) for a, b in pairs},
            )
    result = dict(
        experiment="E005-1.23",
        code=m["code"],
        cases=len(cases),
        plan=PLAN,
        groups=groups,
    )
    save(RUN / "report.json", result)
    for g, methods in groups.items():
        for name, r in methods.items():
            print(
                g,
                name,
                "champion raw -> repaired",
                *[r["configs"]["champion/" + p]["hits"] for p in POLICIES],
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run", "report"))
    a = parser.parse_args()
    if a.action == "report":
        report(manifest())
        return
    with worker_lock(RUN / "run.lock"):
        if a.action == "prepare":
            prepare()
            return
        m = manifest()
        todo = [
            (c, m["files"][str(file("inputs", c).relative_to(RUN))])
            for c in m["cases"]
            if not file("scored", c).exists()
        ]
        with ProcessPoolExecutor(
            max_workers=int(os.getenv("QIHC_CPU_WORKERS", "4"))
        ) as pool:
            for i, _ in enumerate(pool.map(run_case, todo), 1):
                if i % 25 == 0:
                    print("Scored this invocation", i, "/", len(todo), flush=True)
        report(m)


if __name__ == "__main__":
    main()
