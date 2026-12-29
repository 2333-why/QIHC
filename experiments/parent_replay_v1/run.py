"""Recover an existing 32B adapter and run step-aligned controls at 4B."""

import sys
import os
import time

from experiments.blind_transfer_v1.infer import parse
from experiments.binary_language_v1 import frozen
from experiments.pbit_joint_v1.run import optimize, training_status
from . import data as d
from .data import (
    blind,
    student,
    replay,
    preflight,
    load,
    require,
    worker_lock,
    digest,
    value_digest,
)


def fit(t, rows, engine):
    import torch

    s = int(t[1:])
    run = d.folder(t) / "train"
    key = d.fit_key(t)
    sequence = d.order(rows, s)
    require(value_digest(sequence) == key["order"], "order")
    ref = torch.load(d.bridge(s), map_location="cpu", weights_only=True)
    engine.restore(ref)
    torch.manual_seed(s)
    engine.net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    def loss(i):
        if time.time() >= blind.STOP - 30:
            raise TimeoutError("last safe step")
        r = rows[i]
        y = r["ids"] + [engine.tok.eos_token_id]
        weights = student.weights(r, "equal", s)
        require(len(y) == len(weights) and set(weights) == {1.0}, "unit weights")
        v = engine.backward(r["prompt"], y, "nll", weights=weights, reference=ref)
        return dict(case_id=r["id"], tokens=len(y), weighted_tokens=0, loss=v)

    optimize(engine, run, sequence, key["lr"], loss, key)
    meta = training_status(run, len(sequence))
    require(meta["passed"] and meta["weighted_tokens"] == 0, "invalid training")
    # Summation order of file iteration may differ across hosts. Keep the initial duration.
    meta.pop("seconds", None)
    sha = digest(run / "adapter.pt")
    replay.sealed(run / "complete.json", dict(binding=key, sha=sha, status=meta))
    print("TRAINED", t, sha, flush=True)
    for v in engine.params.values():
        v.grad = None
    del ref
    torch.cuda.empty_cache()


def run(t):
    import torch
    from experiments.posttraining_v1.engine import Engine

    with worker_lock(d.folder(t) / "worker.lock"):
        rows, cs, plan = d.verify()
        if (d.folder(t) / "predictions/frozen.json").is_file():
            frozen.manifest(d.folder(t), d.config(t), cs)
            print("COMPLETE", t, flush=True)
            return
        lane = 71 if t == "q32" else 76
        path = d.base_model(t)
        ck = preflight.lane_file(lane)
        require(
            digest(ck) == d.CHECKS[lane]
            and preflight.model_id(path) == load(ck)["binding"]["model"],
            "checkpoint",
        )
        require(os.environ.get("HF_HUB_OFFLINE") == "1", "offline")
        torch.set_num_threads(1)
        torch.manual_seed(17 if lane == 71 else int(t[1:]))
        dev = torch.cuda.get_device_properties(0)
        require(
            "H200" in dev.name
            and dev.total_memory / 2**30 > 100
            and torch.cuda.is_bf16_supported(),
            "device",
        )
        a = torch.ones(8, 8, device="cuda", dtype=torch.bfloat16)
        require(float((a @ a).mean()) == 8, "BF16")
        print(
            "DEVICE",
            t,
            dev.name,
            round(dev.total_memory / 2**30, 1),
            torch.__version__,
            flush=True,
        )
        engine = Engine(path)
        ids = [preflight.encode(engine.tok, c) for c in cs]
        require(value_digest(ids) == plan["prompts"][str(lane)], "token stream")
        if lane == 76:
            require(
                all(len(engine.prefix(r["prompt"])) == r["prefix"] for r in rows),
                "prefix",
            )
            fit(t, rows, engine)
        engine.restore(torch.load(d.weights(t), map_location="cpu", weights_only=True))
        engine.net.eval()
        engine.net.gradient_checkpointing_disable()
        frozen.generate(
            d.folder(t),
            d.config(t),
            cs,
            ids,
            engine.net,
            engine.tok,
            parse,
            d.batch(t),
            dev.name,
        )
        print("COMPLETE", t, flush=True)


if __name__ == "__main__":
    t, stop = sys.argv[1:]
    blind.STOP = int(stop)
    require(blind.STOP > time.time() + 30, "time limit")
    run(t)
