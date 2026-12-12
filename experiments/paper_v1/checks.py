"""Read-only smoke tests of the three job graphs. No model generation on login CPU."""

from contextlib import redirect_stdout
import io
import os
from qihc.experiment_runtime.storage import worker_lock
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import Mock, patch
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import torch
from . import common as cfg, gpu, score
from qihc.experiment_runtime.storage import save, load, digest


def graph(m, cases, records):
    with (
        TemporaryDirectory() as tmp,
        patch.object(cfg, "BASE", Path(tmp)),
        patch.object(cfg, "lock", worker_lock if os.name == "nt" else cfg.lock),
        patch.object(gpu, "restore"),
        patch.object(gpu, "digest", return_value="mock"),
        redirect_stdout(io.StringIO()),
    ):
        for ds in cfg.DS:
            for a in cfg.FIT:
                save(
                    cfg.run("130") / "trained" / ds / a / "complete.json",
                    {"sha": "mock"},
                )
        for c, r in zip(cases, records, strict=True):
            for arm in ("fresh", "oldF", "oldC"):
                save(cfg.pred(arm, c), r)
        fake = Mock()
        fake.evaluate.return_value = {
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"change":{}}'}}
            ]
        }
        for n in ("129", "128", "130"):
            gpu.inference(n, fake, m, cases)
            count = fake.evaluate.call_count
            gpu.inference(n, fake, m, cases)
            if fake.evaluate.call_count != count:
                raise RuntimeError("non-idempotent replay")
        for c in cases:
            for a in (
                "uniform",
                "sa",
                "pt",
                "shuffle",
                "assignment",
                "residual",
                "empty",
                "pbit",
            ):
                if load(cfg.pred(a, c))["model"] != load(cfg.pred("fresh", c))["model"]:
                    raise ValueError(a)


def check_case(item):
    c, row = item
    for a, h in row.items():
        if digest(cfg.pred(a, c)) != h:
            raise ValueError("Stale frozen prediction " + c["id"])
    return len(row)


def preflight(m):
    cases = load(cfg.BASE / "cases.json")
    with ThreadPoolExecutor(max_workers=8) as pool:
        count = sum(pool.map(check_case, zip(cases, m["frozen"], strict=True)))
    shapes = None
    for k, p in m["weights"].items():
        state = torch.load(p, map_location="meta", weights_only=True)
        schema = {name: tuple(v.shape) for name, v in state.items()}
        if shapes is not None and shapes != schema:
            raise ValueError("shape mismatch " + k)
        shapes = schema
    print("verified", count, "frozen endpoints", len(shapes), "adapter tensors")
    sample = []
    for ds in cfg.DS:
        rows = load(cfg.BASE / (ds + "_train.json"))
        print(
            ds,
            len(rows["examples"]),
            Counter(a for r in rows["examples"] for a, x in r["source"].items() if x),
        )
        sample.append(
            next(
                c
                for c in cases
                if c["dataset"] == ds
                and load(cfg.pred("fresh", c))["model"] is not None
            )
        )
    graph(m, sample, [load(cfg.pred("fresh", c)) for c in sample])
    # Run real cached scoring for two cases in temporary storage.
    with TemporaryDirectory() as tmp:
        recs = [
            {a: load(cfg.pred(a, c)) for a in ("fresh", "oldF", "oldC")} for c in sample
        ]
        with (
            patch.object(cfg, "BASE", Path(tmp)),
            patch.object(score, "BASE", Path(tmp)),
            patch.dict(
                cfg.ARMS, {"check": {"M05": "fresh", "M11": "oldF", "M12": "oldC"}}
            ),
        ):
            for c, rec in zip(sample, recs, strict=True):
                for a, r in rec.items():
                    save(cfg.pred(a, c), r)
                score.one(("check", c))
                if len(load(cfg.run("check") / "cases" / (c["id"] + ".json"))) != 3:
                    raise ValueError("smoke")
    print("CHECK PASSED", {k: len(v) for k, v in cfg.ARMS.items()})
