"""Fit two paired continuations from the exact same archived 4B bridge."""

import gc
import os
import sys
import time
import torch
from experiments.posttraining_v1.engine import Engine
from experiments.pbit_joint_v1.run import optimize, training_status
from experiments.blind_transfer_v1.infer import parse
from experiments.blind_transfer_v1.preflight import encode
from experiments.binary_language_v1.frozen import generate
from .data import (
    ARMS,
    OUT,
    LOCK,
    config,
    digest,
    load,
    worker_lock,
    verify,
    bridge,
    sealed,
    blind,
    training_key,
    folder,
    parent,
    require,
)


def fit(s, a, engine, examples, items):
    out = folder(s, a) / "train"
    key = training_key(s, a)
    ref = torch.load(bridge(s), map_location="cpu", weights_only=True)
    engine.restore(ref)
    torch.manual_seed(s)
    engine.net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    order = parent.schedule("guided", s)

    def loss(i):
        if time.time() >= blind.STOP - 30:
            raise TimeoutError("cutoff")
        r = examples[i]
        marks = items[i][str(s)][a]
        y = r["ids"] + [engine.tok.eos_token_id]
        w = parent.weights(dict(r, up=marks), "guided", s)
        require(
            len(y) == len(w) and sum(v > 1 for v in w) == len(marks) and w[-1] == 1,
            "mask alignment",
        )
        v = engine.backward(r["prompt"], y, "nll", weights=w, reference=ref)
        return dict(case_id=r["id"], tokens=len(y), weighted_tokens=len(marks), loss=v)

    optimize(engine, out, order, key["lr"], loss, key)
    status = training_status(out, len(order))
    require(
        status["passed"]
        and status["weighted_tokens"]
        == load(LOCK)["stats"][str(s)][a]["weighted_steps_tokens"],
        "training status",
    )
    sha = digest(out / "adapter.pt")
    sealed(out / "complete.json", dict(binding=key, sha=sha, status=status))
    print("TRAINED", s, a, status["steps"], status["weighted_tokens"], sha, flush=True)
    for v in engine.params.values():
        v.grad = None
    del ref
    gc.collect()
    torch.cuda.empty_cache()


def main(s):
    require(os.environ.get("HF_HUB_OFFLINE") == "1", "offline")
    with worker_lock(OUT / str(s) / "worker.lock"):
        rows, cs, masks = verify()
        parent.check_cases(cs)
        bridge(s)
        torch.set_num_threads(1)
        torch.manual_seed(s)
        gpu = torch.cuda.get_device_properties(0)
        gib = gpu.total_memory / 2**30
        require(gib >= 75 and torch.cuda.is_bf16_supported(), "BF16 device")
        x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        require(float((x @ x).mean()) == 8, "BF16 matmul")
        print("DEVICE", s, gpu.name, gib, torch.__version__, flush=True)
        engine = Engine(parent.SMALL)
        require(
            all(len(engine.prefix(r["prompt"])) == r["prefix"] for r in rows),
            "chat template",
        )
        ids = [encode(engine.tok, c) for c in cs]
        for a in ARMS:
            fit(s, a, engine, rows, masks)
            p = folder(s, a)
            cfg = config(s, a)
            engine.restore(
                torch.load(
                    p / "train/adapter.pt", map_location="cpu", weights_only=True
                )
            )
            engine.net.eval()
            engine.net.gradient_checkpointing_disable()
            print("DECODE", s, a, flush=True)
            generate(
                p,
                cfg,
                cs,
                ids,
                engine.net,
                engine.tok,
                parse,
                64 if gib > 100 else 32,
                gpu.name,
            )
        print("COMPLETE", s)


if __name__ == "__main__":
    main(int(sys.argv[1]))
