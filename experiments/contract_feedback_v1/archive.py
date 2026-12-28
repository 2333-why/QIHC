"""Validate the original frozen file sets before any intervention."""

import json, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from experiments.confirm_v1.common import OUT, MAN, load, digest
from experiments.confirm_v1.assets import BASE
from qihc.experiment_runtime.storage import save

TARGET = BASE / "results/E005-1.55-56_contract"
DOC = Path(__file__).resolve().parents[2] / "docs/experiments/E005_posttraining"
BIND = "fa43af7fb09a5e25050ac4b4bda2ed96ecb2635cf2fb76c0ccd958dfbe910159"


def require(ok, context):
    if not ok:
        raise ValueError(context)


def inputs():
    require(digest(MAN) == BIND, "manifest")
    m = load(MAN)
    require(digest(OUT / "cases.json") == m["cases"], "case file")
    rows = load(OUT / "cases.json")
    require(len(rows) == len({c["id"] for c in rows}) == 1519, "ids")
    return rows


def split(i, c):
    if c["dataset"] != "confirm":
        return c["dataset"]
    return "dev" if i % 50 < 12 else "evaluation"


def old(n):
    return OUT / f"E005-1.{n}"


def getscore(n, c):
    return load(old(n) / "scores" / (c["id"] + ".json"))


def audit():
    cases = inputs()
    require(digest(OUT / "references.json") == load(MAN)["references"], "references")
    bound = {}
    stats = {}
    for n in (46, 47, 48, 49):
        folders = old(n)
        report = load(folders / "report.json")
        require(report == load(DOC / f"E005-1.{n}_report_20261225_001.json"), "report")
        require(
            report["manifest"] == BIND
            and digest(folders / "frozen.json") == report["files"],
            "frozen",
        )
        rows = cases[:1200] if n != 49 else cases[1200:]

        def check(pair):
            c, fs = pair
            r = getscore(n, c)
            require(r["files"] == fs and r["manifest"] == BIND, c["id"])
            return r["scores"]

        pairs = list(zip(rows, load(folders / "frozen.json"), strict=True))
        with ThreadPoolExecutor(8) as pool:
            records = list(pool.map(check, pairs))
        for c, fs in pairs:
            for k, h in fs.items():
                key = k + "/" + c["id"] + ".json"
                require(bound.setdefault(key, h) == h, "shared prediction")
        for ds in sorted(set(c["dataset"] for c in rows)):
            expected = report["groups"][ds]["counts"]
            subset = [
                r for c, r in zip(rows, records, strict=True) if c["dataset"] == ds
            ]
            actual = {
                k: np.asarray([r[k] for r in subset]).sum(axis=(0, 1)).tolist()
                for k in expected
            }
            require(actual == expected, "counts")
        stats[str(n)] = dict(report=digest(folders / "report.json"), count=len(records))

    def check_file(pair):
        name, h = pair
        b = (OUT / "records" / name).read_bytes()
        require(
            hashlib.sha256(b).hexdigest() == h and json.loads(b)["manifest"] == BIND,
            name,
        )

    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(pool.map(check_file, bound.items()), 1):
            if i % 3000 == 0:
                print("verified", i, flush=True)
    data = dict(manifest=BIND, records=len(bound), reports=stats)
    print(data)
    save(TARGET / "verified.json", data)


if __name__ == "__main__":
    audit()
