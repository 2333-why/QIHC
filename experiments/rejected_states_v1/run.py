"""A reference-visible diagnostic on fixed formulations. Never edits models or search."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from experiments.blind_transfer_v1 import common as blind
from experiments.blind_transfer_v1 import replay as frozen
from experiments.target_teacher_v1 import run as old
from experiments.contract_feedback_v1.archive import require
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    worker_lock,
    value_digest,
)
from .paths import trial, SEEDS

HERE = Path(__file__).resolve().parent
OUT = blind.BASE / "results/E005-1.92-93_rejected"
HIST = "fd07768d09e2073033ddba861f86ed1af83d7f56f57e193c62b1b035eb644cae"


def supported(m, g):
    return bool(
        m
        and not m["logic"]
        and not g["logic"]
        and m["variables"] == g["variables"]
        and all((v["lower"], v["upper"]) == (0, 1) for v in m["variables"])
    )


def inputs(mode):
    rev = {
        k: digest(HERE / k)
        for k in (
            "run.py",
            "paths.py",
            "../target_teacher_v1/probe.py",
            "../teacher_certificate_v1/oracle.py",
        )
    }
    if mode == "train":
        rows, key = old.inputs()
        f = old.OUT / "frozen.json"
        require(digest(f) == HIST and load(f)["key"] == key, "prior replay")
        repeats = load(f)["hashes"]
        return [
            (cid, d, g, "parent" if "__" not in cid else "variant", h)
            for (cid, d, g), h in zip(rows, repeats, strict=True)
        ], dict(mode=mode, source=HIST, rev=rev)
    require(mode == "sft", "dataset")
    manifest, cs = blind.inputs()
    token, pk = frozen.manifest("sft", cs)
    path = frozen.archive("sft")
    locked = load(path)
    require(
        locked["binding"]
        == dict(tables=pk, solver=frozen.version(), seeds=list(blind.SEEDS)),
        "solutions already locked",
    )
    refs = blind.OUT / "references.json"
    require(digest(refs) == manifest["references"], "reference")
    truth = load(refs)
    rows = []
    for c in cs:
        cid = c["id"]
        p = blind.pred("sft", c)
        d = blind.decision("sft", c)
        require(
            digest(p) == token["hashes"][cid]
            and digest(d) == locked["hashes"][cid]
            and load(d)["prediction"] == digest(p),
            "frozen input",
        )
        rows.append(
            (cid, load(p)["value"]["model"], truth[cid]["gold"], c["dataset"], None)
        )
    require(Counter(r[3] for r in rows) == blind.COUNT, "rows")
    return rows, dict(mode=mode, source=digest(path), parent=digest(blind.MAN), rev=rev)


def name(mode, i):
    return OUT / mode / "entries" / f"{i:03d}.json"


def one(task):
    mode, i, (cid, m, g, group, h), key = task
    f = name(mode, i)
    meta = dict(
        i=i, id=cid, group=group, version=value_digest(key), row=value_digest([m, g])
    )
    if f.exists():
        require(load(f)["meta"] == meta, "resume")
    else:
        entries = [trial(m, g, cid, s) for s in SEEDS] if supported(m, g) else []
        if h:
            z = old.name(i)
            require(digest(z) == h, "previous labels")
            for before, after in zip(load(z)["trials"], entries, strict=True):
                for u, v in [("heat", "all"), ("uniform", "uniform")]:
                    require(before[u]["cards"] == after[v], "historical parity")
        save(f, dict(meta=meta, entries=entries))
    return digest(f)


def replay(mode):
    rows, key = inputs(mode)
    work = ((mode, i, r, key) for i, r in enumerate(rows))
    hashes = []
    with ProcessPoolExecutor(6) as pool:
        for h in pool.map(one, work):
            hashes.append(h)
            if len(hashes) % 90 == 0:
                print("REPLAY", mode, len(hashes), flush=True)
    print(
        "SEALED",
        mode,
        frozen.sealed(OUT / mode / "frozen.json", dict(key=key, hashes=hashes)),
    )


if __name__ == "__main__":
    cmd, mode = sys.argv[1:]
    require(mode in ("sft", "train"), "mode")
    with worker_lock(OUT / mode / "worker.lock"):
        if cmd == "replay":
            replay(mode)
        elif cmd == "report":
            from .score import report

            report(mode)
        else:
            raise ValueError(cmd)
