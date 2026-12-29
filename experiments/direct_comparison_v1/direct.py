"""One assignment from exactly one decode. No program, search, reference or retry."""

import json
import re
import sys
from pathlib import Path

from experiments.blind_transfer_v1 import common as parent
from experiments.blind_transfer_v1.common import (
    BASE,
    MAN,
    load,
    digest,
    value_digest,
    require,
    inputs,
)
from experiments.blind_transfer_v1.infer import allocate
from experiments.blind_transfer_v1.preflight import lane_file, model_id
from experiments.blind_transfer_v1.replay import sealed
from experiments.binary_language_v1 import frozen
from qihc.modeling.generation import complete_object

OUT = BASE / "results/E005-1.102_direct"
LANES = {t: i for i, tags in parent.LANES.items() for t in tags if t != "equal"}
RUNS = {
    "q32": ("base", "fresh", "sft"),
    "small": ("llama", "qwen25", "qwen4"),
    "large": ("gemma", "glm"),
}
EXPECTED = "82a6882d6ac1fe79f2c5f3285c369782d551327c4492825df38de1b772c16fcb"


def prompt(c):
    q = c["question"].replace(" Return the maximization objective.", "")
    n = len(c["variable_names"])
    return (
        "Solve this binary optimization problem directly. Find the best feasible "
        "assignment you can. Check the constraints and objective before you answer.\n\n"
        + q
        + '\n\nReturn only one JSON object of the form {"solution":[0,1,...]}. '
        + f"Give exactly {n} binary integers in the order x0 through x{n-1}. "
        "Return the assignment itself. Omit explanations, models and code."
    )


def encode(tok, c):
    ids = tok.apply_chat_template(
        [dict(role="user", content=prompt(c))],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    require(0 < len(ids) < 8192, "prompt length")
    return ids


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate keys")
    return dict(pairs)


def parse(c, text):
    """Accept unambiguous binary representations. Never infer missing bits."""
    raw = complete_object(text) or text.strip()
    n = len(c["variable_names"])
    try:
        z = json.loads(raw, object_pairs_hook=unique)
        if isinstance(z, dict):
            if "solution" in z:
                z = z["solution"]
            elif set(z) == set(c["variable_names"]):
                z = [z[k] for k in c["variable_names"]]
            else:
                raise ValueError("no solution")
        if isinstance(z, str) and re.fullmatch(r"[01]+", z):
            z = [int(b) for b in z]
        if (
            not isinstance(z, list)
            or len(z) != n
            or any(type(b) not in (int, float) or b not in (0, 1) for b in z)
        ):
            raise ValueError("binary vector")
        return dict(raw=text, x=[int(b) for b in z], failure=None)
    except (ValueError, RecursionError, OverflowError, TypeError) as e:
        return dict(raw=text, x=None, failure=type(e).__name__)


def check(t):
    return OUT / "checks" / (t + ".json")


def binding(t):
    lane = LANES[t]
    _, cs = inputs()
    require(digest(MAN) == EXPECTED, "input manifest")
    p = lane_file(lane)
    b = load(p)["binding"]
    path = parent.CHECKPOINTS[t]
    require(
        t in b["tags"] and b["inputs"] == EXPECTED and b["model"] == model_id(path),
        "checkpoint",
    )
    if t in ("sft", "fresh"):
        adapter, h = b["weights"][t]
        require(digest(Path(adapter)) == h, "adapter")
    return cs, dict(
        tag=t,
        source=digest(p),
        manifest=EXPECTED,
        script=digest(Path(__file__)),
        prompts=value_digest([prompt(c) for c in cs]),
    )


def preflight(group):
    from transformers import AutoTokenizer

    for t in RUNS[group]:
        cs, conf = binding(t)
        tok = AutoTokenizer.from_pretrained(
            parent.CHECKPOINTS[t], local_files_only=True
        )
        ids = [encode(tok, c) for c in cs]
        h = sealed(
            check(t),
            dict(binding=conf, tokens=value_digest(ids), longest=max(map(len, ids))),
        )
        print(t, len(ids), max(map(len, ids)), h, flush=True)


def cfg(t):
    return dict(
        tag=t,
        direct=digest(Path(__file__)),
        batch=digest(Path(frozen.__file__)),
        decoder=parent.code(["infer.py"]),
        check=digest(check(t)),
    )


def run(t):
    import torch

    torch.manual_seed(17)
    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_properties(0)
    gib = gpu.total_memory / (2**30)
    require(gib >= 75 and torch.cuda.is_bf16_supported(), "GPU")
    x = torch.ones((8, 8), dtype=torch.bfloat16, device="cuda")
    require(float((x @ x).mean()) == 8, "bf16 matmul")
    print("DEVICE", t, gpu.name, gib, torch.__version__, flush=True)
    cs, b = binding(t)
    z = load(check(t))
    require(z["binding"] == b, "binding")
    lane = LANES[t]
    net, tok, engine = allocate(lane, parent.CHECKPOINTS[t])
    if engine is not None:
        if t != "base":
            path, h = load(lane_file(lane))["binding"]["weights"][t]
            require(digest(Path(path)) == h, "adapter hash")
            engine.restore(torch.load(path, map_location="cpu", weights_only=True))
        engine.net.gradient_checkpointing_disable()
        net.eval()
    ids = [encode(tok, c) for c in cs]
    require(value_digest(ids) == z["tokens"], "identical tokens")
    batch = (
        (32 if gib > 100 else 4) if lane in (71, 74, 75) else (64 if gib > 100 else 32)
    )
    frozen.generate(OUT / t, cfg(t), cs, ids, net, tok, parse, batch, gpu.name)


def execute(group):
    import gc
    import torch

    for t in RUNS[group]:
        f = OUT / t
        if (f / "predictions/frozen.json").exists():
            frozen.manifest(f, cfg(t), inputs()[1])
            print("COMPLETE", t, flush=True)
            continue
        run(t)
        gc.collect()
        torch.cuda.empty_cache()
    print("COMPLETE", group, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    require(cmd in ("gpu", "preflight"), "mode")
    for g in sys.argv[2:]:
        (execute if cmd == "gpu" else preflight)(g)
