"""CPU-side offline tokenizer, weight-index and adapter validation for each lane."""

from pathlib import Path
from collections import defaultdict
import sys
from qihc.modeling.active_protocol_v2 import model_prompt
from experiments.confirm_v1.common import model_files
from .common import (
    OUT,
    MAN,
    OLD,
    PARENT,
    LANES,
    CHECKPOINTS,
    inputs,
    require,
    digest,
    code,
    value_digest,
    load,
    save,
)

TAIL = (
    "\nReconstruct the model independently from the original text. "
    "Before returning the required JSON, check indices, units, inequality "
    "directions, quantifiers and the optimization direction. Output only the model."
)


def prompt(c):
    return (
        model_prompt(dict(question=c["question"], variable_names=c["variable_names"]))
        + TAIL
    )


def encode(tok, c):
    ids = tok.apply_chat_template(
        [dict(role="user", content=prompt(c))],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    require(0 < len(ids) < 8192, "prompt bound")
    return ids


def lane_file(lane):
    return OUT / "checks" / f"{lane}.json"


def model_id(path):
    from safetensors import safe_open

    index = load(path / "model.safetensors.index.json")["weight_map"]
    shards = defaultdict(list)
    for k, v in index.items():
        require(Path(v).name == v and v.endswith(".safetensors"), "unsafe shard name")
        shards[v].append(k)
    for shard, names in shards.items():
        with safe_open(path / shard, framework="np") as reader:
            require(set(reader.keys()) == set(names), shard + " index")
    meta = model_files(path)
    for p in sorted(path.glob("*.jinja")):
        meta[p.name] = [p.stat().st_size, digest(p)]
    return dict(path=str(path), metadata=meta, tensors=len(index))


def preflight(lane):
    from transformers import AutoTokenizer, AutoConfig
    from experiments.intervention_replay_v1.shared import version

    _, cs = inputs()
    path = CHECKPOINTS[LANES[lane][0]]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    if lane == 74:
        from transformers import Gemma3ForConditionalGeneration as loader

        require(loader.config_class is type(cfg), "gemma architecture")
    else:
        from transformers import AutoModelForCausalLM

        require(type(cfg) in AutoModelForCausalLM._model_mapping, "architecture")
    lengths = [len(encode(tok, c)) for c in cs]
    meta = model_id(path)
    adapters = {}
    if lane == 71:
        require(digest(OLD / "manifest.json") == PARENT, "parent")
        old = load(OLD / "manifest.json")
        require(meta["metadata"] == old["model_files"], "backbone changed")
        for k in ("fresh", "sft", "equal"):
            p = Path(old["weights"][k])
            require(digest(p) == old["hashes"][k], "adapter " + k)
            adapters[k] = [str(p), old["hashes"][k]]
    result = dict(
        lane=lane,
        tags=LANES[lane],
        inputs=digest(MAN),
        model=meta,
        weights=adapters,
        template=code(["preflight.py"]),
        prompts=value_digest([prompt(c) for c in cs]),
        max_input=max(lengths),
        architecture=cfg.model_type,
    )
    f = lane_file(lane)
    if f.exists():
        old = load(f)
        require(old["binding"] == result, "preflight changed")
    else:
        save(f, dict(revision=version(), binding=result))
    print(
        "OFFLINE_READY",
        lane,
        path.name,
        len(cs),
        max(lengths),
        meta["tensors"],
        digest(f),
        flush=True,
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        preflight(int(arg))
