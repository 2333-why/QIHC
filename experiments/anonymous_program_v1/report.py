"""Open labels only after matching each frozen anonymous solution to its hash."""

from collections import Counter, defaultdict
import csv
import io
import json
import hashlib
import os
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import numpy as np
from experiments.chain_scale_v1.report import paired
from experiments.paper_evidence_v1.questions import payload_of
from . import study as s
from .study import (
    require,
    digest,
    load,
    value_digest,
    sealed,
    worker_lock,
    ROOT,
    COUNT,
    SEEDS,
    ARMS,
)

ZIP = ROOT / "pbit_anonymous.zip"
REPORT = ROOT / "report.json"


def labels(path, ids):
    with ZipFile(path) as z:

        def rows(name):
            return csv.DictReader(
                io.StringIO(z.read(name + ".csv").decode("utf-8-sig"))
            )

        inputs = {r["id"]: payload_of(r["question"]) for r in rows("new_requests")}
        keys = {
            r["id"]: (r["family"], int(r["n"]))
            for r in rows("writer_questions")
            if r["panel"] == "New"
            and r["model"] == "Qwen3-32B"
            and r["stage"] == "continued"
        }
        goals = defaultdict(set)
        for r in rows("rank_optima"):
            if r["panel"] == "New":
                goals[r["id"]].add(int(r["solution"]))
    require(
        set(keys) == set(ids) == set(goals) and sum(map(len, goals.values())) == 10987,
        "keys",
    )
    require(
        len(set(keys.values())) == 18 and set(Counter(keys.values()).values()) == {24},
        "strata",
    )
    return [keys[k] for k in ids], [goals[k] for k in ids], [inputs[k] for k in ids]


def records():
    frozen = load(s.FROZEN)
    require(
        frozen["plan"] == digest(s.PLAN) and len(frozen["hashes"]) == COUNT, "frozen"
    )
    p, programs = s.plan()
    require(load(s.PLAN) == p, "bindings")
    data = []
    for i, h in enumerate(frozen["hashes"]):
        file = s.CACHE / f"{i:03}.json"
        require(digest(file) == h, "sealed record")
        r = load(file)
        require(
            r["key"] == value_digest([frozen["plan"], i, programs[i]])
            and r["check"] == value_digest(r["data"]),
            "binding",
        )
        require([q["seed"] for q in r["data"]] == list(SEEDS), "seed order")
        data.append(r["data"])
    return p, programs, data


def score(cells, goals, data):
    ok = np.empty((COUNT, len(SEEDS), len(ARMS)), int)
    for i, rr in enumerate(data):
        for j, r in enumerate(rr):
            a, b, c, d = r["choices"]
            require(
                (a is None) == (b is None) == (c is None) == (r["dense"][0] is None),
                "arms",
            )
            require((d is None) == (r["dense"][1] is None), "writer")
            require(not r["dense"][0] or a == b == c, "single-site branch")
            require(r["dense"] == rr[0]["dense"], "coupling")
            ok[i, j] = [int(x in goals[i]) for x in r["choices"]]
    tests = paired(
        cells,
        [100 * (ok[:, :, 0] - ok[:, :, j]) for j in range(1, 4)],
        ARMS[1:],
        seed=165,
    )

    def totals(u):
        vals = ok[u].reshape(-1, 4)
        return dict(
            questions=len(u),
            positions=len(vals),
            dense=sum(data[i][0]["dense"][0] is True for i in u),
            missing=sum(data[i][0]["dense"][0] is None for i in u),
            hits=dict(zip(ARMS, vals.sum(0).tolist())),
            percent=dict(zip(ARMS, (vals.mean(0) * 100).tolist())),
        )

    out = dict(overall=totals(list(range(COUNT))), family={}, without={}, tests=tests)
    for f in sorted(set(c[0] for c in cells)):
        out["family"][f] = totals([i for i, c in enumerate(cells) if c[0] == f])
        out["without"][f] = totals([i for i, c in enumerate(cells) if c[0] != f])
    return out


def package(summary, raw, cells, goals, decisions, inputs):
    def encode(a):
        return json.dumps(a, separators=(",", ":"), ensure_ascii=False).encode()

    cases = [
        dict(
            index=i,
            family=k[0],
            n=k[1],
            original=inputs[i],
            programs=p,
            goals=sorted(g),
        )
        for i, (p, k, g) in enumerate(zip(raw, cells, goals, strict=True))
    ]
    files = {
        "summary.json": encode(summary),
        "cases.json": encode(cases),
        "returns.json": encode(decisions),
        "plan.json": s.PLAN.read_bytes(),
        "frozen.json": s.FROZEN.read_bytes(),
        "README.md": NOTES.encode(),
    }
    hashes = {k: hashlib.sha256(b).hexdigest() for k, b in files.items()}
    files["SHA256SUMS"] = "".join(f"{v}  {k}\n" for k, v in hashes.items()).encode()
    meta = dict(
        source=s.SOURCE,
        plan=digest(s.PLAN),
        frozen=digest(s.FROZEN),
        checks=hashes,
        results=summary,
    )
    print("REPORT", sealed(REPORT, meta))
    tmp = ZIP.with_suffix(".part")
    with ZipFile(tmp, "w") as f:
        for k, v in files.items():
            f.writestr(ZipInfo(k, (2027, 1, 2, 0, 0, 0)), v, compress_type=ZIP_DEFLATED)
    if ZIP.exists():
        require(digest(tmp) == digest(ZIP), "different archive")
        tmp.unlink()
    else:
        tmp.replace(ZIP)
    print("RELEASE", digest(ZIP), ZIP.stat().st_size)


NOTES = """# Anonymous numerical programs

The two original drafts for each index are continued and SFT, in that order.
Only a fresh permutation of numerical coefficients enters each solver call.
The question type and optima are joined after all answers are frozen.
Returns contain, in order, continued guided, continued single site, continued
sample only and SFT guided. A null is a failure. Integer masks place variable
zero in the least significant bit. Order gives the old index at each new index.
Each of 432 questions occurs with 16 seeds. Each of six families has 24
questions per size. Tests use graph/question means, a two-sided sign flip
and bootstrap stratified by family and size with 10000 draws and seed 165.
The three comparisons share a Holm correction. No new model calls.
"""


def main():
    with worker_lock(ROOT / "report.lock"):
        p, raw, data = records()
        path = Path(os.environ["QIHC_SECONDARY"])
        ids, _ = s.training_inputs(path)
        cells, goals, inputs = labels(path, ids)
        package(score(cells, goals, data), raw, cells, goals, data, inputs)


if __name__ == "__main__":
    main()
