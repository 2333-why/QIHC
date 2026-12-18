"""Paired daily screen with immutable inputs, offline inference and staged reports."""

import os, sys, time, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from qihc.experiment_runtime.storage import (
    load,
    save,
    value_digest,
    digest,
    worker_lock,
)
from experiments.intervention_replay_v1.shared import RESULTS, version
from experiments.structure_ablation_v1 import study as prior
from experiments.sampler_transfer_v1 import run as sampler
from experiments.paper_v1.score import inputs
from .methods import witness_pool, verify_drafts, control, js

OUT = RESULTS / "E005-1.36-37_witness_lns"
PLAN = OUT / "manifest.json"
PARENT = "2ef501346a8c457b015dfc230e8bca743a6a6604a7884bd7198e977c33aff804"
SEEDS = prior.SEEDS
WAVES = prior.WAVES


def path(part, c):
    return OUT / part / (c["id"] + ".json")


def code():
    return {
        p.name: digest(p)
        for p in Path(__file__).parent.glob("*.py")
        if not p.name.startswith("test")
    }


def fingerprint(m):
    def rows(label):
        return sorted(js({k: v for k, v in r.items() if k != "id"}) for r in m[label])

    return (m["variables"], m["objective"], rows("constraints"), rows("logic"))


def freeze(row):
    c = row["case"]
    a = row["models"]["compile"]
    ip = sampler.file("inputs", c)
    if digest(ip) != inputs()[str(ip.relative_to(sampler.RUN))]:
        raise ValueError("old input digest")
    options = load(ip)["models"]
    opts = [
        ("anchor", options["anchor"]),
        ("mixed", options["mixed"]),
        ("self", row["models"]["self"]),
    ]
    result = dict(case=c, a=a, b=None, source="none", questions=[], ends={})
    if a is None:
        return result
    p = prior.file("predictions", c)
    if digest(p) != load(prior.file("scores", c))["prediction"]:
        raise ValueError("old prediction digest")
    branches = load(p)["branches"][value_digest(a)]
    for s in SEEDS:
        ep = branches[str(s)]["end"]
        result["ends"][str(s)] = {
            k: ep[k]
            for k in ("prefix", "raw", "repaired", "prefix_evaluations", "evaluations")
        }
    for name, b in opts:
        if b is not None and fingerprint(a) != fingerprint(b):
            if [v["name"] for v in b["variables"]] != [
                v["name"] for v in a["variables"]
            ]:
                continue
            result.update(
                b=b,
                source=name,
                questions=witness_pool(a, b, c["id"], result["ends"]["17"]),
            )
            break
    return result


def verify():
    m = load(PLAN)
    if (
        m["code"] != code()
        or digest(OUT / "inputs.json") != m["inputs"]
        or digest(prior.PLAN) != PARENT
    ):
        raise ValueError("snapshot changed")
    return m, load(OUT / "inputs.json")


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(OUT / "prepare.lock"):
        if PLAN.exists():
            verify()
            print("READY", digest(PLAN))
            return
        if digest(prior.PLAN) != PARENT:
            raise ValueError("wrong source")
        old, rows = prior.verify()
        if len(rows) != 990 or len({r["case"]["id"] for r in rows}) != 990:
            raise ValueError("wrong cohort")
        tok = AutoTokenizer.from_pretrained(old["model"], local_files_only=True)
        if not list(Path(old["model"]).glob("*.safetensors")) or any(
            len(tok.encode(str(i), add_special_tokens=False)) != 1 for i in range(8)
        ):
            raise ValueError("model files")
        frozen = []
        with ProcessPoolExecutor(max_workers=4) as pool:
            for i, r in enumerate(pool.map(freeze, rows), 1):
                frozen.append(r)
                if i % 100 == 0:
                    print("prepared", i)
        counts = {
            ds: dict(
                Counter(
                    (r["source"] + ("_probe" if r["questions"] else "_empty"))
                    for r in frozen
                    if r["case"]["dataset"] == ds
                )
            )
            for ds in ("nlco", "dcp")
        }
        save(OUT / "inputs.json", frozen)
        save(
            PLAN,
            dict(
                revision=version(),
                code=code(),
                model=old["model"],
                parent=PARENT,
                inputs=digest(OUT / "inputs.json"),
                seeds=SEEDS,
                waves=WAVES,
                counts=counts,
            ),
        )
        print("READY", counts, digest(PLAN))


def predict(row, rank):
    c = row["case"]
    return dict(
        feedback=verify_drafts(row, rank),
        control={
            s: control(c, row["a"], ep["prefix"], int(s), rank)
            for s, ep in row["ends"].items()
        },
    )


def gpu():
    import torch
    from experiments.posttraining_v1.engine import Engine

    with worker_lock(OUT / "gpu.lock"):
        m, rows = verify()
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("need one BF16 GPU")
        props = torch.cuda.get_device_properties(0)
        x = torch.ones(64, 64, dtype=torch.bfloat16, device="cuda")
        if props.total_memory < 75 * 1024**3 or (x @ x)[0, 0].item() != 64:
            raise RuntimeError("GPU preflight")
        print(props, torch.__version__, torch.version.cuda, m["revision"])
        torch.manual_seed(17)
        engine = Engine(Path(m["model"]))
        engine.net.eval()
        for i, row in enumerate(rows, 1):
            p = path("predictions", row["case"])
            if not p.exists():
                q = prior.Queries(engine)
                t = time.monotonic()
                record = predict(row, q.rank)
                save(
                    p,
                    dict(
                        record,
                        calls=q.log,
                        seconds=time.monotonic() - t,
                        manifest=digest(PLAN),
                    ),
                )
            if i == 1 or i % 20 == 0:
                print("predicted", i)
            if i in WAVES:
                subprocess.run(
                    [sys.executable, "-u", "-m", __package__ + ".score", str(i)],
                    check=True,
                )
        print(
            "COMPLETE",
            digest(OUT / "E005-1.36/report.json"),
            digest(OUT / "E005-1.37/report.json"),
        )


if __name__ == "__main__":
    {"gpu": gpu, "prepare": prepare}[sys.argv[1]]()
