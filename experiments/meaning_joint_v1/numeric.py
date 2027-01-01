"""Bind generated settings, saved masks and exact references before reading rule logits."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.meaning_pair_v1.report import table
from . import design as d, reference, study as s
from .design import (
    ROOT,
    SEEDS,
    TAGS,
    N,
    load,
    need,
    sealed,
    digest,
    value_digest,
    worker_lock,
)

PANEL = "99a2391715396635c268889d917f405cd943da8add6dbeb6072b244c8668acf4"
OUT = ROOT / "tables"
LOCK = ROOT / "numeric.json"
FILES = ("settings.json", "answers.csv", "optima.json")


def original():
    with ZipFile(d.BASE) as z:
        data = {}
        for row in d.prior.read(z, "returns"):
            key = row["graph"], row["writer"], int(row["seed"])
            data[key] = tuple(
                None if row[arm] == "" else int(row[arm])
                for arm in ("pre_raw_mask", "pre_full_mask")
            )
        need(len(data) == N * len(TAGS) * len(SEEDS), "base returns")
        return data


def answers(gs, items, hashes):
    before = original()
    for name, models, cfg in items:
        path = s.path(name)
        need(hashes[name] == digest(path), "hash")
        saved = s.check(path, cfg, models)
        for tag in TAGS:
            for i, seed in enumerate(SEEDS):
                v = None if models[tag] is None else saved[tag][i]
                row = dict(graph=name, writer=tag, seed=seed)
                for field in s.FIELDS:
                    row[field] = v[field] if v else None
                need(
                    (row["raw0"], row["early0"]) == before[name, tag, seed],
                    "preexisting masks",
                )
                row.update(
                    {"draws" + str(j): v["streams"][j] if v else "" for j in range(4)}
                )
                yield row


def collect():
    with worker_lock(ROOT / "aggregate.lock"):
        need(digest(d.LOCK) == PANEL, "plan")
        gs, cfg, items = s.jobs()
        frozen = load(d.FROZEN)
        references = load(d.REFERENCES)
        need(
            frozen["settings"] == cfg
            and set(frozen["files"]) == set(gs)
            and references["panel"] == PANEL
            and references["code"] == digest(Path(reference.__file__))
            and set(references["values"]) == set(gs),
            "sources",
        )
        OUT.mkdir(exist_ok=True)
        settings = sealed(OUT / FILES[0], gs)
        exact = sealed(OUT / FILES[2], references["values"])
        tmp = OUT / "answers.part"
        data = list(answers(gs, items, frozen["files"]))
        table(tmp, data)
        target = OUT / FILES[1]
        if target.exists():
            need(digest(tmp) == digest(target), "older snapshot")
            tmp.unlink()
        else:
            tmp.replace(target)
        need(
            settings == digest(d.INPUTS)
            and exact == value_digest(references["values"]),
            "exact references",
        )
        record = dict(
            panel=PANEL,
            code=digest(Path(__file__)),
            frozen=digest(d.FROZEN),
            references=digest(d.REFERENCES),
            files={f: digest(OUT / f) for f in FILES},
        )
        print("NUMERIC", len(data), sealed(LOCK, record))


def read():
    cfg = load(LOCK)
    need(
        cfg["code"] == digest(Path(__file__))
        and cfg["panel"] == PANEL
        and cfg["files"] == {f: digest(OUT / f) for f in FILES},
        "numeric release",
    )
    gs = load(OUT / FILES[0])
    exact = load(OUT / FILES[2])
    cases = sorted(gs)
    col = {key: i for i, key in enumerate(cases)}
    hits = {
        tag: np.full((N, len(SEEDS), 2, len(s.FIELDS)), -1, dtype=np.int8)
        for tag in TAGS
    }
    with (OUT / FILES[1]).open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            name = r["graph"]
            g = gs[name]
            block = hits[r["writer"]][col[name], SEEDS.index(int(r["seed"]))]
            need((block == -1).all(), "duplicate")
            block[:] = 0
            if not r["raw0"]:
                need(not any(r[k] for k in s.FIELDS), "invalid request")
                continue
            for j, field in enumerate(s.FIELDS):
                x = int(r[field])
                for t, cond in enumerate(("same", "opposite")):
                    value = reference.value(g, x, t)
                    need(
                        0 <= x < 1 << g["n"] and value <= exact[name][cond],
                        "correct value",
                    )
                    block[t, j] = int(value == exact[name][cond])
    need(all((m >= 0).all() for m in hits.values()), "complete tensor")
    return gs, hits


if __name__ == "__main__":
    collect()
