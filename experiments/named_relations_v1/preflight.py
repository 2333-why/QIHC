"""Reuse the frozen model files, decoder and generic prompt from E005-1.71."""

import sys
from pathlib import Path
from experiments.blind_transfer_v1 import preflight as old
from experiments.blind_transfer_v1 import common as previous
from experiments.blind_transfer_v1.replay import sealed
from .common import (
    MAN,
    PARENT,
    LANE,
    code,
    checks,
    digest,
    inputs,
    value_digest,
    require,
    load,
)


def verify(tag, cs):
    lane = LANE[tag]
    desc = old.lane_file(lane)
    parent = load(desc)["binding"]
    require(
        parent["inputs"] == PARENT
        and parent["template"] == previous.code(["preflight.py"]),
        "prior config",
    )
    require(tag in parent["tags"], "prior label")
    path = previous.CHECKPOINTS[tag]
    require(old.model_id(path) == parent["model"], "weight index and model revision")
    if lane == 71:
        p, h = parent["weights"][tag]
        require(digest(Path(p)) == h, "adapter")
    d = dict(
        parent=digest(desc),
        manifest=digest(MAN),
        tag=tag,
        prompts=value_digest([old.prompt(c) for c in cs]),
        code=code("preflight"),
        runtime=previous.code(["common.py", "infer.py", "preflight.py"]),
    )
    return path, d


def preflight(tag):
    from transformers import AutoTokenizer

    _, cs = inputs()
    path, b = verify(tag, cs)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    sizes = [len(old.encode(tok, c)) for c in cs]
    sha = sealed(checks(tag), dict(binding=b, longest=max(sizes)))
    print("CHECKED", tag, len(cs), max(sizes), sha, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        preflight(tag)
