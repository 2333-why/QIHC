"""Use exactly the existing checkpoints, prompts, parser and greedy decode."""

import os, sys
from pathlib import Path
from experiments.blind_transfer_v1 import common as prior
from experiments.blind_transfer_v1.infer import parse
from experiments.blind_transfer_v1.preflight import lane_file, model_id, encode
from experiments.blind_training_v1.data import trained
from experiments.binary_language_v1 import frozen
from .cohort import (
    OUT,
    MAN,
    panel,
    code,
    require,
    digest,
    value_digest,
    load,
    sealed,
    EXPECTED,
)

TEST = ("q32", "q4")


def check(t):
    return OUT / "checks" / (t + ".json")


def setup(t):
    require(t in TEST, "tag")
    lane = 71 if t == "q32" else 76
    root = prior.CHECKPOINTS["fresh" if t == "q32" else "qwen4"]
    f = lane_file(lane)
    meta = load(f)["binding"]
    require(meta["inputs"] == EXPECTED and meta["model"] == model_id(root), "model")
    if t == "q32":
        p, h = meta["weights"]["fresh"]
        a = Path(p)
    else:
        a = trained(17, "guided") / "adapter.pt"
        h = load(a.parent / "complete.json")["sha"]
    require(digest(a) == h, "adapter")
    z = dict(
        code=code("infer"),
        parent=prior.code(["preflight.py", "infer.py"]),
        inputs=digest(MAN),
        adapter=h,
        tag=t,
        model=digest(f),
    )
    return root, a, z


def preflight(t):
    from transformers import AutoTokenizer

    cs = panel()
    p, _, z = setup(t)
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    ids = [encode(tok, c) for c in cs]
    h = sealed(
        check(t), dict(binding=z, prompts=value_digest(ids), longest=max(map(len, ids)))
    )
    print(t, len(ids), max(map(len, ids)), h, flush=True)


def config(t):
    return dict(
        tag=t,
        input=digest(check(t)),
        decoder=code("infer"),
        examples=digest(MAN),
        generator=digest(Path(frozen.__file__)),
        protocol=prior.code(["preflight.py", "infer.py"]),
    )


def run(t):
    import torch
    from experiments.posttraining_v1.engine import Engine

    require(os.environ.get("HF_HUB_OFFLINE") == "1", "offline")
    cs = panel()
    p, a, z = setup(t)
    meta = load(check(t))
    require(meta["binding"] == z, "check")
    folder = OUT / t
    if (folder / "predictions/frozen.json").exists():
        frozen.manifest(folder, config(t), cs)
        print("COMPLETE", t)
        return
    torch.manual_seed(17)
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_properties(0)
    gib = gpu.total_memory / (2**30)
    require(
        gib >= (120 if t == "q32" else 75) and torch.cuda.is_bf16_supported(), "GPU"
    )
    m = torch.ones(8, 8, dtype=torch.bfloat16, device="cuda")
    require(float((m @ m).mean()) == 8, "bf16")
    print("DEVICE", t, gpu.name, gib, torch.__version__, flush=True)
    e = Engine(p)
    e.restore(torch.load(a, map_location="cpu", weights_only=True))
    e.net.eval()
    e.net.gradient_checkpointing_disable()
    ids = [encode(e.tok, c) for c in cs]
    require(meta["prompts"] == value_digest(ids), "native tokenizer")
    batch = 16 if t == "q32" else (64 if gib > 100 else 32)
    frozen.generate(folder, config(t), cs, ids, e.net, e.tok, parse, batch, gpu.name)


if __name__ == "__main__":
    cmd = sys.argv[1]
    require(cmd in ("gpu", "preflight"), "operation")
    for t in sys.argv[2:]:
        (run if cmd == "gpu" else preflight)(t)
