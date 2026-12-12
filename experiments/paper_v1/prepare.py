from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments.local_edits_v1 import data as old
from experiments.pbit_stack_v1 import common as stack
from experiments.pbit_dual_v1 import common as dual
from experiments.dcp_transfer_v1 import common as transfer
from experiments.witness_verifier_v1 import common as witness
from experiments.witness_verifier_v1.evidence import parent_id
from experiments.sampler_transfer_v1 import run as parent
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    value_digest,
    worker_lock,
)
from .common import BASE, ROOT, DS, MAN, ARMS, pred, sources, verify
from .sampling import labels


def checked(p, h):
    if digest(p) != h:
        raise ValueError("Changed input " + str(p))
    return load(p)


def cohort(item):
    c, h = item
    data = checked(parent.file("inputs", c), h)
    fresh = load(witness.path("candidate", c))
    if fresh["model"] != data["models"]["fresh"]:
        raise ValueError(c["id"])
    fp = load(transfer.path("historical", c, "fingerprints"))
    frozen = {"fresh": fresh}
    for a, key, name in [
        ("oldF", "old_feedback", transfer.historical(c)["old_feedback"]),
        ("oldC", "double_review", "incumbent_C"),
    ]:
        r = load(stack.path("predictions", c, name))
        if value_digest(r["model"]) != fp[key]:
            raise ValueError("Stale historical feedback")
        frozen[a] = r
    anchor = load(transfer.path("inputs", c, "anchor"))
    if value_digest(anchor["model"]) != fp["anchor"]:
        raise ValueError(c["id"])
    if fresh["model"] == anchor["model"] and (
        fresh["model"] is not None or fresh.get("error") == anchor.get("error")
    ):
        proposal = load(old.path("proposal", c, "feedback"))
        frozen["local"] = dict(
            load(old.path("pred", c, "feedback")),
            proposal_calls=proposal.get("calls", []),
            reused="1.25",
        )
    for a, r in frozen.items():
        save(pred(a, c), r)
    return {a: digest(pred(a, c)) for a in frozen}


def training(ds, cases, pool):
    if ds == "nlco":
        paths = load(stack.RUN / "training.json")["files"]
        blocks = [checked(Path(p), h)["modeling"] for p, h in paths.items()]
    else:
        m = load(dual.RUN / "manifest.json")
        orig = [checked(Path(p), m["files"][p]) for p in m["training"]]
        blocks = [[r, *r["augmented"]] for r in orig]
    rows = [b[0] for b in blocks] + [r for b in blocks for r in b[1:]]
    ids = {c["id"] for c in cases}
    texts = {c["question"] for c in cases}
    examples = []
    for r in rows:
        c = r["case"]
        if parent_id(c["id"]) in ids or c["question"] in texts:
            raise ValueError("Overlap: " + c["id"])
        examples.append({k: r[k] for k in ("case", "candidate", "gold", "cards")})
    target = BASE / (ds + "_train.json")
    key = value_digest([examples, digest(Path(__file__).with_name("sampling.py"))])
    if target.exists() and load(target)["key"] == key:
        return
    for r, lab in zip(examples, pool.map(labels, examples), strict=True):
        r["source"] = lab
    save(target, dict(key=key, examples=examples, n=len(blocks)))
    print(ds, "training", len(blocks), len(examples))


def prepare():
    from transformers import AutoTokenizer
    from importlib.metadata import version

    with worker_lock(BASE / "prepare.lock"):
        if MAN.exists():
            verify()
            print("Already prepared")
            return
        for folder, fn in [
            (parent.RUN, "E005-1.23_report_20261202_001.json"),
            (old.RUN, "E005-1.25_report_20261213_001.json"),
        ]:
            if digest(folder / "report.json") != digest(
                ROOT / "docs/experiments/E005_posttraining" / fn
            ):
                raise ValueError(fn)
        prev = load(parent.RUN / "manifest.json")
        m = load(old.RUN / "manifest.json")
        cases = checked(old.RUN / "cases.json", m["files"]["cases.json"])
        if (
            cases != prev["cases"]
            or Counter(c["dataset"] for c in cases) != {"nlco": 780, "dcp": 210}
            or len({c["id"] for c in cases}) != 990
        ):
            raise ValueError("Unexpected cohort")
        s = load(stack.RUN / "manifest.json")
        t = load(transfer.RUN / "manifest.json")
        weights = {a: s["checkpoints"][a] for a in ("sft", "solver_rl", "sdpo", "pvcd")}
        weights.update(m["adapters"])
        for ds in DS:
            weights["judge_" + ds] = m["judges"][ds]
            weights["editor_" + ds] = str(
                old.RUN / "trained" / (ds + "_editor") / "adapter.pt"
            )
        if load(witness.RUN / "manifest.json")["generator"] != {
            d: weights[d] for d in DS
        }:
            raise ValueError("Generator mismatch")
        files = {}
        for p in set(weights.values()):
            h = files[p] = digest(Path(p))
            if h != t["files"].get(p, s["files"].get(p, h)):
                raise ValueError(p)
        for f, h in s["model_files"].items():
            from experiments.dcp_external_v2.identity import sha

            if sha(Path(m["model"]) / f) != h:
                raise ValueError(f)
        AutoTokenizer.from_pretrained(m["model"], local_files_only=True)
        deps = {
            a: version(a)
            for a in ("torch", "transformers", "numpy", "pyscipopt", "ortools")
        }
        print("dependencies", deps)
        with ProcessPoolExecutor(max_workers=4) as pool:
            for ds in DS:
                training(ds, cases, pool)
            tasks = [
                (
                    c,
                    prev["files"][
                        str(parent.file("inputs", c).relative_to(parent.RUN))
                    ],
                )
                for c in cases
            ]
            frozen = []
            for i, row in enumerate(pool.map(cohort, tasks), 1):
                frozen.append(row)
                if i % 100 == 0:
                    print("freeze", i)
        save(BASE / "cases.json", cases)
        for p in [
            BASE / "cases.json",
            *(BASE / (d + "_train.json") for d in DS),
            parent.RUN / "manifest.json",
            old.RUN / "manifest.json",
        ]:
            files[str(p)] = digest(p)
        save(
            MAN,
            dict(
                code=parent.code(),
                files=files,
                model=m["model"],
                weights=weights,
                source=sources(),
                arms=ARMS,
                dependencies=deps,
                frozen=frozen,
            ),
        )
        print("READY", Counter(a for row in frozen for a in row))
