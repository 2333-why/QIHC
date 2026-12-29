"""Offline model inference. The typed language replaces the general declaration schema."""

import sys
from experiments.blind_transfer_v1.infer import allocate
from .common import LANE, OUT, code, parent, check, digest, load, require, value_digest
from .preflight import verify
from .notation import encode, parse
from .frozen import generate


def settings(t):
    return dict(
        check=digest(check(t)),
        code=code("infer", "frozen", "notation"),
        tag=t,
        decoder=parent.code(["infer.py"]),
    )


def run(t):
    import torch
    from transformers import __version__

    torch.manual_seed(17)
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_properties(0)
    gib = gpu.total_memory / (2**30)
    require(gib >= 75 and torch.cuda.is_bf16_supported(), "GPU")
    m = torch.ones(8, 8, dtype=torch.bfloat16, device="cuda")
    require(float((m @ m).mean()) == 8, "bf16")
    print("DEVICE", t, gpu.name, gib, torch.__version__, __version__, flush=True)
    root, cs, b = verify(t)
    z = load(check(t))
    require(z["key"] == b, "prompt settings")
    net, tok, _ = allocate(LANE[t], root)
    ids = [encode(tok, c) for c in cs]
    require(z["tokenized"] == value_digest(ids), "template mismatch")
    size = (16 if gib > 100 else 4) if LANE[t] in (74, 75) else 24
    generate(OUT / t, settings(t), cs, ids, net, tok, parse, size, gpu.name)


if __name__ == "__main__":
    run(sys.argv[1])
