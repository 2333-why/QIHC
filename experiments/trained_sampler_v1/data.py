"""Train-only action labels; held-out prompts observe only the common prefix."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from experiments.sampler_transfer_v1 import run as parent
from experiments.sampler_transfer_v1.search import METHODS, endpoints
from experiments.witness_verifier_v1 import common as witness
from experiments.witness_verifier_v1.evidence import parent_id
from experiments.dcp_transfer_v1 import common as transfer
from qihc.experiment_runtime.pbit_control import seed
from qihc.experiment_runtime.storage import digest, load, save, worker_lock
from qihc.generic.bounded import objective, violations

RUN = Path(
    os.getenv(
        "QIHC_TRAINED_SAMPLER_RUN",
        parent.external.BASE / "results/E005-1.24_trained_sampler",
    )
)
ARMS = ("champion", "joint")
ROLES = ("pooled", *METHODS)
STEPS = 160


def source_hashes():
    return {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}


def prompt(model, method, x):
    v = model["variables"]
    r = violations(model, x)
    info = dict(
        solver=method,
        n=len(v),
        constraints=len(model["constraints"]),
        logic=len(model["logic"]),
        binary=sum(z["lower"] == 0 and z["upper"] == 1 for z in v),
        active_bounds=sum(y in (z["lower"], z["upper"]) for y, z in zip(x, v)),
        sense=model["objective"]["sense"],
        objective=float(objective(model, x)),
        violated=int((r > 0).sum()),
        max_violation=float(r.max()),
        total_violation=float(r.sum()),
        assignment=x,
    )
    return (
        "Choose the final 256 evaluations after 1792 evaluations. 0: continue current sampler; "
        "1: use one/two-coordinate local repair. Prefer original feasibility, then objective. "
        "Return only 0 or 1. Prefix state:\n" + json.dumps(info, separators=(",", ":"))
    )


def quality(gold, x):
    if violations(gold, x).sum() > 0:
        return (0, 0)
    return (
        1,
        float(objective(gold, x)) * (1 if gold["objective"]["sense"] == "max" else -1),
    )


def label_example(item):
    ds, row = item
    case, gold = row["case"], row["gold"]
    cid = case["id"]
    model = row.get("candidate")
    if model is None or model["variables"] != gold["variables"]:
        model = gold
    rows = []
    for method in METHODS:
        for s in (13, 31, 47):
            result = endpoints(model, method, cid, s)
            a, b = [quality(gold, result[p]) for p in ("raw", "repaired")]
            rows.append(
                dict(
                    id=cid,
                    dataset=ds,
                    method=method,
                    replicate=s,
                    prompt=prompt(model, method, result["prefix"]),
                    label=None if a == b else int(b > a),
                )
            )
    return rows


def prepare():
    with worker_lock(RUN / "prepare.lock"):
        if (RUN / "manifest.json").exists():
            m = load(RUN / "manifest.json")
            if m["source"] != source_hashes() or any(
                digest(RUN / n) != h for n, h in m["files"].items()
            ):
                raise ValueError("Prepared files or experiment implementation changed")
            return
        old = load(parent.RUN / "manifest.json")
        archived = (
            parent.external.ROOT
            / "docs/experiments/E005_posttraining/E005-1.23_report_20261202_001.json"
        )
        if digest(parent.RUN / "report.json") != digest(archived):
            raise ValueError("E005-1.23 report mismatch")
        cases = old["cases"]
        t = load(transfer.RUN / "manifest.json")
        corpus_path = transfer.RUN / "corpus.json"
        if digest(corpus_path) != t["files"][str(corpus_path)]:
            raise ValueError("Training corpus mismatch")
        corpus = load(corpus_path)
        test_ids = {c["id"] for c in cases}
        test_text = {c["question"] for c in cases}
        templates = {c["template"] for c in cases if c["dataset"] == "dcp"}
        items = [(ds, row) for ds in ("nlco", "dcp") for row in corpus[ds]]
        for ds, row in items:
            c = row["case"]
            if (
                parent_id(c["id"]) in test_ids
                or c["question"] in test_text
                or (ds == "dcp" and c["template"] in templates)
            ):
                raise ValueError("Training overlaps evaluation cohort")
        train, val = [], []
        audit = Counter()
        with ProcessPoolExecutor(max_workers=4) as pool:
            for i, batch in enumerate(pool.map(label_example, items), 1):
                for row in batch:
                    audit[f"{row['dataset']}/{row['method']}/{row['label']}"] += 1
                    if row["label"] is not None:
                        split = (
                            val
                            if seed(row["dataset"], parent_id(row["id"]), "validation")
                            % 5
                            == 0
                            else train
                        )
                        split.append(row)
                if i % 50 == 0:
                    print(
                        "Training-source examples processed",
                        i,
                        "/",
                        len(items),
                        flush=True,
                    )
        for role in ROLES:
            if {
                r["label"] for r in train if role == "pooled" or r["method"] == role
            } != {0, 1}:
                raise ValueError(f"Missing action supervision for {role}: {audit}")
        save(RUN / "train.json", train)
        save(RUN / "validation.json", val)
        queries, answers = {}, {}
        for i, c in enumerate(cases, 1):
            inp = parent.file("inputs", c)
            if digest(inp) != old["files"][str(inp.relative_to(parent.RUN))]:
                raise ValueError(f"Changed parent input: {inp}")
            models = load(inp)["models"]
            scored = load(parent.file("scored", c))
            for arm in ARMS:
                m = models[arm]
                records = scored["scores"][scored["models"][arm]]
                for method in METHODS:
                    for s in parent.stack.seed_list(c, method):
                        key = json.dumps(
                            [c["dataset"], c["id"], arm, method, s],
                            separators=(",", ":"),
                        )
                        prefix = records[f"{method}/prefix/{s}"]["x"]
                        queries[key] = (
                            prompt(m, method, prefix) if m is not None else None
                        )
                        answers[key] = [
                            records[f"{method}/{p}/{s}"] for p in parent.POLICIES
                        ]
            if i % 100 == 0:
                print("Held-out prefix records", i, "/", len(cases), flush=True)
        save(RUN / "queries.json", queries)
        save(RUN / "outcomes.json", answers)
        save(RUN / "cases.json", cases)
        w = load(witness.RUN / "manifest.json")
        adapter = Path(w["judge"])
        if digest(adapter) != w["files"][str(adapter)]:
            raise ValueError("Changed initialization adapter")
        save(
            RUN / "manifest.json",
            dict(
                code=parent.code(),
                source=source_hashes(),
                model=w["model"],
                adapter=str(adapter),
                files={
                    n: digest(RUN / n)
                    for n in (
                        "queries.json",
                        "outcomes.json",
                        "train.json",
                        "validation.json",
                        "cases.json",
                    )
                },
                audit=audit,
                train=len(train),
                validation=len(val),
                queries=len(queries),
                steps=STEPS,
            ),
        )
        print("READY", len(train), len(val), len(queries), dict(audit), flush=True)
