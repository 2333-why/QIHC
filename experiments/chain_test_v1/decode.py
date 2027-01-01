"""One writer per job with a bound list of prompts and no external model access."""

import os
import sys
import time

from .design import (
    LOCK,
    OUT,
    WRITERS,
    digest,
    inputs,
    model,
    panel,
    prev,
    require,
    value_digest,
    worker_lock,
)


def config(tag):
    return dict(tag=tag, adapter=WRITERS[tag], panel=digest(LOCK), batch=16)


def status():
    for tag in WRITERS:
        root = OUT / tag / "predictions"
        print(
            tag,
            len(list(root.glob("nz*.json"))),
            "locked",
            (root / "frozen.json").is_file(),
        )


def run(tag, end):
    import torch

    require(tag in WRITERS and end > time.time() + 30, "wall clock")
    require(
        all(
            os.environ.get(k) == "1"
            for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
        ),
        "offline",
    )
    panel.b.STOP = end
    folder = OUT / tag
    with worker_lock(folder / "gpu.lock"):
        plan, cs = inputs()
        cfg = config(tag)
        if (folder / "predictions/frozen.json").is_file():
            hashes, _ = prev.frozen.manifest(folder, cfg, cs)
            for c in cs:
                require(
                    digest(prev.frozen.prediction(folder, c)) == hashes[c["id"]],
                    "cache",
                )
            print("ALREADY SEALED", tag)
            return
        root, path = model(tag)
        torch.set_num_threads(1)
        torch.manual_seed(plan["inference_seed"])
        dev = torch.cuda.get_device_properties(0)
        require(
            "H200" in dev.name
            and dev.total_memory > 100 * 2**30
            and torch.cuda.is_bf16_supported(),
            "device",
        )
        x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        require(float((x @ x).mean()) == 8, "matmul")
        print("CHECKED", dev.name, dev.total_memory, torch.__version__, tag)
        net, tok, engine = prev.infer.allocate(71, root)
        engine.restore(torch.load(path, map_location="cpu", weights_only=True))
        net.eval()
        net.gradient_checkpointing_disable()
        ids = [panel.preflight.encode(tok, c) for c in cs]
        require(plan["encoded"] == value_digest(ids), "changed tokens")
        prev.frozen.generate(
            folder, cfg, cs, ids, net, tok, prev.infer.parse, 16, dev.name
        )


if __name__ == "__main__":
    if sys.argv[1] == "status":
        status()
    else:
        run(sys.argv[1], int(sys.argv[2]))
