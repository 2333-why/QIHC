"""Archive raw predictions only after the four independently sealed manifests agree."""

import gzip
import json
import os
from pathlib import Path

from qihc.experiment_runtime.storage import digest, load, value_digest, worker_lock
from .design import OUT, LOCK, WRITERS, inputs, require, prev, sealed
from .decode import config

PACKED = OUT / "predictions.json.gz"
BIND = OUT / "sources.json"


def pack():
    with worker_lock(OUT / "assembly.lock"):
        _, cases = inputs()
        binding = {
            tag: prev.frozen.manifest(OUT / tag, config(tag), cases) for tag in WRITERS
        }
        data = {}
        for tag, (checks, meta) in binding.items():
            entries = data[tag] = {}
            for c in cases:
                k = c["id"]
                p = prev.frozen.prediction(OUT / tag, c)
                require(digest(p) == checks[k], "input has changed")
                record = load(p)
                require(
                    record["case_id"] == k
                    and record["settings"] == config(tag)
                    and value_digest(record) == checks[k],
                    "record identity",
                )
                entries[k] = record
            print("READ", tag, len(entries), flush=True)
        if not PACKED.exists():
            tmp = PACKED.with_suffix(".partial")
            with open(tmp, "wb") as f:
                f.write(
                    gzip.compress(
                        json.dumps(data, ensure_ascii=False).encode(), mtime=0
                    )
                )
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(PACKED)
        require(json.loads(gzip.decompress(PACKED.read_bytes())) == data, "archive")
        identity = dict(
            panel=digest(LOCK),
            payload=digest(PACKED),
            files={k: v[1]["predictions"] for k, v in binding.items()},
        )
        print("ARCHIVE", sealed(BIND, identity), identity)
        for file in [LOCK, BIND, PACKED] + [
            OUT / (s + ".json") for s in ("cases", "graphs", "references", "optima")
        ]:
            print(file.name, file.stat().st_size, digest(file))


def check_data(data, manifest, cases):
    require(manifest["panel"] == digest(LOCK), "study manifest")
    require(set(data) == set(WRITERS), "writers")
    for tag, rows in data.items():
        expected = {}
        for c in cases:
            k = c["id"]
            r = rows[k]
            require(
                r["case_id"] == k
                and r["settings"] == config(tag)
                and r["prompt_tokens"] > 0
                and 0 < r["completion_tokens"] <= 4096,
                "misassigned data",
            )
            expected[k] = value_digest(r)
        require(
            set(expected) == set(rows)
            and value_digest(dict(settings=config(tag), hashes=expected))
            == manifest["files"][tag],
            "original prediction manifest",
        )
    for c in cases:
        require(
            len({data[k][c["id"]]["prompt_tokens"] for k in WRITERS}) == 1,
            "inconsistent prompt lengths",
        )


def local():
    from .design import verify, SEEDS, TESTS

    h = load(LOCK)
    require(
        h["writers"] == WRITERS
        and h["seeds"] == list(SEEDS)
        and h["tests"] == list(TESTS),
        "study settings",
    )
    for stem in ("cases", "graphs"):
        require(digest(OUT / (stem + ".json")) == h[stem], "inputs")
    cases, graphs = load(OUT / "cases.json"), load(OUT / "graphs.json")
    verify(graphs, cases)
    m = load(BIND)
    require(digest(PACKED) == m["payload"], "archive digest")
    data = json.loads(gzip.decompress(PACKED.read_bytes()))
    check_data(data, m, cases)
    return cases, graphs, data
