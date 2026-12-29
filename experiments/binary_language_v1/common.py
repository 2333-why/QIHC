"""A separate result root on the original 504-question manifest."""

from pathlib import Path
from experiments.blind_transfer_v1 import common as parent
from experiments.blind_transfer_v1.replay import sealed
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    worker_lock,
    value_digest,
)
from experiments.contract_feedback_v1.archive import require

HERE = Path(__file__).resolve().parent
OUT = parent.BASE / "results/E005-1.95_binary"
LANE = {parent.LANES[j][0]: j for j in range(72, 77)}
MAN = "82a6882d6ac1fe79f2c5f3285c369782d551327c4492825df38de1b772c16fcb"


def inputs(t):
    require(t in LANE and digest(parent.MAN) == MAN, "task")
    return parent.inputs()


def code(*names):
    return {k: digest(HERE / (k + ".py")) for k in names}


def check(t):
    return OUT / t / "check.json"


def destination(t, mode="predictions"):
    require(t in LANE, "label")
    return OUT / t / mode


def file(t, c, mode="predictions"):
    return destination(t, mode) / (c["id"] + ".json")
