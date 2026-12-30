"""Offline decoder. The two writers share prompts and never inspect references."""

import os
import sys
import time

from .design import (
    LOCK,
    OUT,
    WRITERS,
    digest,
    frozen,
    infer,
    inputs,
    model,
    panel,
    require,
    value_digest,
    worker_lock,
)


def config(tag):
    return dict(panel=digest(LOCK), tag=tag, adapter=WRITERS[tag], batch=16)


def run(tag, end):
    import torch

    require(tag in WRITERS and end > time.time() + 30, "GPU window")
    require(
        os.environ.get("HF_HUB_OFFLINE") == "1"
        and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
        "offline mode",
    )
    panel.b.STOP = end
    folder = OUT / tag
    with worker_lock(folder / "gpu.lock"):
        plan, cs = inputs()
        cfg = config(tag)
        if (folder / "predictions/frozen.json").exists():
            frozen.manifest(folder, cfg, cs)
            print("ALREADY FROZEN", tag)
            return
        root, adapter = model(tag)
        torch.set_num_threads(1)
        torch.manual_seed(17)
        dev = torch.cuda.get_device_properties(0)
        require(
            "H200" in dev.name
            and dev.total_memory > 100 * 2**30
            and torch.cuda.is_bf16_supported(),
            "GPU",
        )
        x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        require(float((x @ x).mean()) == 8, "BF16")
        print("DEVICE", dev.name, round(dev.total_memory / 2**30, 1), torch.__version__)
        net, tok, engine = infer.allocate(71, root)
        engine.restore(torch.load(adapter, map_location="cpu", weights_only=True))
        net.eval()
        net.gradient_checkpointing_disable()
        ids = [panel.preflight.encode(tok, c) for c in cs]
        require(value_digest(ids) == plan["encoded"], "prompt hashes")
        frozen.generate(folder, cfg, cs, ids, net, tok, infer.parse, 16, dev.name)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
