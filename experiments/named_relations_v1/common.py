"""Shared paths and integrity checks for E005-1.86 to E005-1.88."""

from pathlib import Path
import itertools
from experiments.blind_transfer_v1.common import (
    SEEDS,
    STOP,
    BASE,
    load,
    digest,
    save,
    worker_lock,
    value_digest,
    require,
)

OUT = BASE / "results/E005-1.86-88_named"
MAN = OUT / "manifest.json"
LANE = {"fresh": 71, "sft": 71, "gemma": 74, "qwen25": 73}
HERE = Path(__file__).resolve().parent
COUNT = {"MCP": 100, "MIS": 100, "MVC": 100}
PARENT = "82a6882d6ac1fe79f2c5f3285c369782d551327c4492825df38de1b772c16fcb"


def code(*files):
    return {k: digest(HERE / (k + ".py")) for k in files}


def inputs():
    h = load(MAN)
    p = OUT / "cases.json"
    require(h["code"] == code("common", "data") and digest(p) == h["cases"], "inputs")
    cs = load(p)
    require(len(cs) == len({c["id"] for c in cs}) == sum(COUNT.values()), "count")
    return h, cs


def checks(t):
    require(t in LANE, "tag")
    return OUT / "preflight" / (t + ".json")


def folder(t, stage="predictions"):
    require(t in LANE and stage in ("predictions", "decisions"), "stage")
    return OUT / stage / t


def file(t, c, stage="predictions"):
    return folder(t, stage) / (c["id"] + ".json")


def relation(question):
    """Two lines in the external prompt. No family field or task instruction."""
    lines = question.splitlines()
    names = lines[4].split(": ", 1)[1].removesuffix(".").split(", ")
    if len(set(names)) != len(names) or not all(names):
        raise ValueError("ambiguous names")
    index = {a: i for i, a in enumerate(names)}
    pairs = set()
    for text in lines[5].split(": ", 1)[1].removesuffix(".").split(", "):
        ends = text.split(" and ")
        if len(ends) != 2 or any(a not in index for a in ends):
            raise ValueError("ambiguous endpoint")
        a, b = sorted(index[e] for e in ends)
        if a == b or (a, b) in pairs:
            raise ValueError("loop or duplicate")
        pairs.add((a, b))
    other = set(itertools.combinations(range(len(names)), 2)) - pairs
    return len(names), pairs, other
