"""An input binding shared across hardware lanes. GPU processes never call git."""

from pathlib import Path
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    worker_lock,
    value_digest,
)
from experiments.confirm_v1.assets import BASE, ROOT as SMALL
from experiments.contract_feedback_v1.archive import require
from experiments.confirm_v1.common import SEEDS
from datetime import datetime, timezone

OUT = BASE / "results/E005-1.71-76_blind"
MAN = OUT / "manifest.json"
COIL = BASE / "data/blind-transfer-v1/COIL-DEL.zip"
PUB = Path("/inspire/hdd/global_public/public_models")
CHECKPOINTS = {
    "fresh": BASE / "models/Qwen3-32B",
    "sft": BASE / "models/Qwen3-32B",
    "equal": BASE / "models/Qwen3-32B",
    "base": BASE / "models/Qwen3-32B",
    "llama": PUB / "meta-llama/Llama-3.1-8B-Instruct",
    "qwen25": PUB / "Qwen/Qwen2.5-7B-Instruct",
    "gemma": PUB / "google/gemma-3-27b-it",
    "glm": PUB / "zai-org/GLM-4-32B-0414",
    "qwen4": SMALL,
}
LANES = {
    71: ["fresh", "sft", "equal", "base"],
    72: ["llama"],
    73: ["qwen25"],
    74: ["gemma"],
    75: ["glm"],
    76: ["qwen4"],
}
COUNT = {"novel": 432, "coil": 72}
STOP = int(datetime(2026, 12, 29, 15, 20, tzinfo=timezone.utc).timestamp())
OLD = BASE / "results/E005-1.46-49_confirm"
PARENT = "fa43af7fb09a5e25050ac4b4bda2ed96ecb2635cf2fb76c0ccd958dfbe910159"


def code(files):
    return {f: digest(Path(__file__).parent / f) for f in files}


def inputs():
    m = load(MAN)
    require(
        code(m["code"]) == m["code"] and digest(OUT / "cases.json") == m["cases"],
        "case or data revision",
    )
    cs = load(OUT / "cases.json")
    require(
        len(cs) == len({c["id"] for c in cs}) == sum(COUNT.values()), "number of cases"
    )
    return m, cs


def output(tag):
    require(tag in CHECKPOINTS, "unknown tag")
    return OUT / "predictions" / tag


def pred(tag, c):
    return output(tag) / (c["id"] + ".json")


def decision(tag, c):
    return OUT / "decisions" / tag / (c["id"] + ".json")
