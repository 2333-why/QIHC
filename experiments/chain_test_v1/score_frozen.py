"""Score the flat replay manifest without changing the pinned trajectory generator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import study as s
from .study import require, digest, load, sealed, OUT, value_digest, worker_lock


def validate(header, cfg, graphs):
    hashes = header["tracks"]
    require(
        header == dict(cfg, tracks=hashes) and set(hashes) == set(graphs),
        "flat replay manifest",
    )
    return hashes


def tasks():
    jobs, graphs, cfg = s.source()
    hashes = validate(load(s.SEAL), cfg, graphs)
    for name, h in hashes.items():
        require(digest(s.file(name)) == h, "frozen decisions")
    references = {}
    for name in ("references", "optima"):
        f = OUT / (name + ".json")
        require(digest(f) == load(s.LOCK)[name], "reference digest")
        references[name] = load(f)
    work = []
    for job in jobs:
        c = job[0]
        key = c["id"]
        name = c["graph"]
        work.append(
            (
                job,
                hashes[name],
                graphs[name],
                references["references"][key],
                references["optima"][key],
            )
        )
    return cfg, work


def grade(args):
    name = args[0][0]["graph"]
    file = OUT / "graded" / (name + ".json")
    key = value_digest([digest(Path(__file__)), args])
    if file.exists():
        old = load(file)
        require(
            old["input"] == key and old["hash"] == value_digest(old["row"]),
            "score cache",
        )
        return old["row"]
    row = s.grade_one(args)
    sealed(file, dict(input=key, row=row, hash=value_digest(row)))
    return row


def score(workers):
    require(1 <= workers <= 16, "worker bound")
    cfg, items = tasks()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for record in pool.map(grade, items):
            rows.append(record)
            if len(rows) % 24 == 0:
                print("SCORE", len(rows), flush=True)
    r = dict(
        binding=cfg,
        freeze=digest(s.SEAL),
        rows=sealed(OUT / "rows.json", rows),
        **s.summarize(rows),
    )
    print("REPORT", sealed(s.REPORT, r), r["tests"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    with worker_lock(OUT / "stage.lock"):
        score(p.parse_args().workers)
