"""Bind the model revision and the exact new tokenized prompts on the CPU."""

import sys
from experiments.blind_transfer_v1.preflight import lane_file, model_id
from .common import (
    LANE,
    MAN,
    parent,
    inputs,
    require,
    code,
    check,
    load,
    sealed,
    digest,
    value_digest,
)
from .notation import prompt, encode


def verify(t):
    _, cs = inputs(t)
    p = lane_file(LANE[t])
    b = load(p)["binding"]
    root = parent.CHECKPOINTS[t]
    require(
        b["inputs"] == MAN and t in b["tags"] and model_id(root) == b["model"],
        "identical model",
    )
    key = dict(
        tag=t,
        man=MAN,
        config=digest(p),
        code=code("common", "notation", "preflight"),
        prompts=value_digest([prompt(c) for c in cs]),
    )
    return root, cs, key


def preflight(t):
    from transformers import AutoTokenizer

    root, cs, key = verify(t)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    ids = [encode(tok, c) for c in cs]
    largest = max(map(len, ids))
    sha = sealed(check(t), dict(key=key, tokenized=value_digest(ids), largest=largest))
    print(t, len(cs), largest, sha, flush=True)


if __name__ == "__main__":
    for t in sys.argv[1:]:
        preflight(t)
