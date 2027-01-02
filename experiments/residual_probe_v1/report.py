"""Join frozen numerical responses to the published anonymous replay."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import numpy as np
from experiments.chain_scale_v1.report import paired
from . import study as s
from .study import (
    require,
    digest,
    value_digest,
    load,
    sealed,
    worker_lock,
    ROOT,
    COUNT,
    ARMS,
    SEEDS,
)

BASE = "da17fe0fbc226a32b1be1c31f399a126d612fe5f9bedabd82773019486644f13"
REPORT = ROOT / "report.json"
RELEASE = ROOT / "pbit_probes.zip"


def records():
    freeze = load(s.FROZEN)
    require(freeze["plan"] == digest(s.PLAN) and len(freeze["hashes"]) == COUNT, "plan")
    settings, bank = s.plan()
    require(settings == load(s.PLAN), "implementation")
    out = []
    for i, h in enumerate(freeze["hashes"]):
        f = s.CACHE / f"{i:03}.json"
        require(digest(f) == h, "row hash")
        r = load(f)
        require(
            r["key"] == value_digest([freeze["plan"], i, bank[i]])
            and r["check"] == value_digest(r["data"]),
            "frozen record",
        )
        require([q["seed"] for q in r["data"]] == list(SEEDS), "seeds")
        out.append(r["data"])
    return settings, out


def source(path, settings):
    require(digest(path) == BASE, "prior archive")
    with ZipFile(path) as z:
        plan, cases, rows = [
            json.loads(z.read(k + ".json")) for k in ("plan", "cases", "returns")
        ]
    require(
        plan == settings["source"] and len(cases) == len(rows) == COUNT, "reference"
    )
    return cases, rows


def validate(r, anchor):
    require(
        r["seed"] == anchor["seed"]
        and r["signature"] == anchor["code"][0]
        and r["choices"][0] == anchor["choices"][0],
        "different input or return",
    )
    a, b, c = r["choices"]
    mode = r["status"]
    if mode == "missing":
        require(a is None and b is None and c is None and r["cost"] is None, "invalid")
        return
    steps, tail, cost, active = r["cost"]
    require(a is not None and b is not None and c is not None, "answers")
    if mode == "coupled":
        require(
            1 <= steps <= 37
            and 0 <= tail <= 2
            and 1 <= active <= 37
            and cost >= 112 + active
            and not anchor["dense"][0],
            "coupled",
        )
    else:
        require(
            mode in ("free", "dense", "single")
            and (mode == "dense") == anchor["dense"][0]
            and a == b == c
            and r["cost"] == [0 if mode == "dense" else 37, 0, 112, 0],
            "same",
        )


def score(cases, old, runs):
    cells = [(c["family"], c["n"]) for c in cases]
    require(len(Counter(cells)) == 18 and set(Counter(cells).values()) == {24}, "cells")
    hits = np.zeros((COUNT, len(SEEDS), 3), int)
    for i, (c, g, rr) in enumerate(zip(cases, old, runs, strict=True)):
        require(i == c["index"], "index")
        goals = set(c["goals"])
        for j, (r, p) in enumerate(zip(rr, g, strict=True)):
            validate(r, p)
            hits[i, j] = [int(v in goals) for v in r["choices"]]

    def group(sub):
        data = hits[sub].reshape(-1, 3)
        rows = [r for i in sub for r in runs[i]]
        obs = [r["cost"] for r in rows if r["status"] == "coupled"]
        return dict(
            questions=len(sub),
            positions=len(rows),
            statuses=dict(Counter(r["status"] for r in rows)),
            hits=dict(zip(ARMS, data.sum(0).tolist())),
            percent=dict(zip(ARMS, (100 * data.mean(0)).tolist())),
            active_totals=np.array(obs, dtype=int).reshape(-1, 4).sum(0).tolist(),
        )

    tests = paired(
        cells,
        [100 * (hits[:, :, 0] - hits[:, :, j]) for j in [1, 2]],
        ARMS[1:],
        seed=166,
    )
    return dict(
        overall=group(list(range(COUNT))),
        family={
            f: group([i for i, t in enumerate(cells) if t[0] == f])
            for f in sorted({k[0] for k in cells})
        },
        tests=tests,
    )


NOTES = """# Row and aggregate feedback

Open together with the anonymous release identified in plan.json and by
the SHA256 of pbit_anonymous.zip below. The same case order and seeds
link responses to prior anonymized inputs. This archive has no code.
Each record gives three masks in the original coordinates. Order is
row feedback, coordinate differences at fixed budget, and a random
antithetic pair at fixed budget. Missing responses have three nulls.
Cost gives the number of coordinate blocks, the number of final singles,
the per-chain slot count for replay of the full row path with coordinate
probes, and the number of original blocks with at least two constrained
variables. Active totals sum these fields on coupled trials only. The
third count includes the initial assignment and all recorded candidates.
Every executed method used 16 chains and 112 slots per chain.
No new tokens. Use 10000 stratified paired draws and two-sided sign flips,
seed 166, and apply Holm to both differences at the 432-question level.
"""


def main(path):
    with worker_lock(ROOT / "report.lock"):
        conf, returns = records()
        cases, old = source(path, conf)
        report = score(cases, old, returns)

        def encode(v):
            return json.dumps(v, allow_nan=False, separators=(",", ":")).encode()

        files = {
            "summary.json": encode(report),
            "returns.json": encode(returns),
            "README.md": (NOTES + "\n" + BASE + "  pbit_anonymous.zip\n").encode(),
            "plan.json": s.PLAN.read_bytes(),
            "frozen.json": s.FROZEN.read_bytes(),
        }
        hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
        files["SHA256SUMS"] = "".join(f"{h}  {k}\n" for k, h in hashes.items()).encode()
        print("REPORT", sealed(REPORT, dict(base=BASE, checks=hashes, results=report)))
        temp = RELEASE.with_suffix(".part")
        with ZipFile(temp, "w") as z:
            for name, b in files.items():
                z.writestr(
                    ZipInfo(name, (2027, 1, 2, 0, 0, 0)), b, compress_type=ZIP_DEFLATED
                )
        if RELEASE.exists():
            require(digest(temp) == digest(RELEASE), "replay changed")
            temp.unlink()
        else:
            temp.replace(RELEASE)
        print("RELEASE", digest(RELEASE), RELEASE.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("previous", type=Path)
    main(p.parse_args().previous)
