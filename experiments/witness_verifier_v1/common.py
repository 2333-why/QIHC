"""Frozen parent, separate evaluation labels and independent run directory."""

import os
from pathlib import Path

from experiments.dcp_transfer_v1 import common as parent
from experiments.dcp_external_v2.identity import sha
from qihc.experiment_runtime.storage import load

RUN = Path(
    os.environ.get("QIHC_VERIFIER_RUN", parent.prior.BASE / "results/E005-1.21_witness")
)
ARCHIVE = (
    parent.ROOT
    / "docs/experiments/E005_posttraining/E005-1.20_report_20261129_001.json"
)
SOURCES = ("uniform", "pbit", "pbit_clamp")
JUDGES = ("frozen", "trained")


def path(stage, case):
    return RUN / stage / case["dataset"] / (case["id"] + ".json")


def source_files():
    # Read local code on the offline GPU; Git is needed only during CPU preparation.
    return {
        str(p.relative_to(parent.ROOT).as_posix()): sha(p)
        for tree in ("experiments", "qihc")
        for p in (parent.ROOT / tree).rglob("*")
        if p.is_file() and (p.suffix == ".py" or p.name in ("run.sh", "config.json"))
    }


def state(verify=False, inference=False):
    m = load(RUN / "manifest.json")
    if m["source_files"] != source_files():
        raise ValueError("Runtime differs from the prepared experiment")
    if verify:
        for name, expected in m["files"].items():
            f = Path(name)
            if (
                inference
                and f.is_relative_to(RUN)
                and f.relative_to(RUN).parts[0]
                in ("fingerprints", "reference", "history", "parent_loss_ids.json")
            ):
                continue
            if sha(f) != expected:
                raise ValueError(f"Changed input: {name}")
    return m
