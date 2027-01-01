"""Offline single-token inference with a separate checkpoint after each chunk."""

import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

from experiments.meaning_factor_v1.decode import inference, prior_gpu
from . import design as d
from .design import ROOT, digest, load, need, sealed, value_digest, worker_lock

LOG = ROOT / "chunks"
SOURCES = ROOT / "sources.json"
RAW = ROOT / "raw.json.gz"


def binding(lane, tag):
    need(tag in d.LANES[lane], "lane")
    return dict(
        panel=digest(d.LOCK),
        tag=tag,
        lane=lane,
        source=[
            digest(Path(f))
            for f in (__file__, prior_gpu.__file__, inference.infer.__file__)
        ],
    )


def path(tag, index):
    return LOG / tag / f"{index:03d}.json"


def validate(part, settings, index, keys=None):
    table = part["table"]
    need(
        part["protocol"] == settings
        and part["index"] == index
        and part["hash"] == value_digest(table),
        "immutable",
    )
    need(len(table) == d.CHUNK and (keys is None or set(table) == set(keys)), "keys")
    for h, r in table.items():
        need(
            len(h) == 64
            and len(r) == 3
            and type(r[0]) is int
            and 0 < r[0] < 1024
            and all(math.isfinite(x) for x in r[1:]),
            "valid logit pair",
        )
    return table


def score(tag, lane, batches, net, tok, end, meta):
    vocab, lookup, buckets = batches
    labels = list(vocab.values())
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    order = sorted(buckets, key=lambda x: (len(buckets[x][0]), x))
    need(len(order) % d.CHUNK == 0 and d.CHUNK % d.BATCH == 0, "chunk shape")
    settings = binding(lane, tag)
    files = []
    for k in range(0, len(order), d.CHUNK):
        i = k // d.CHUNK
        file = path(tag, i)
        keys = order[k : k + d.CHUNK]
        if not file.exists():
            data = {}
            for start in range(0, len(keys), d.BATCH):
                need(time.time() + 35 < end, "resume on next allocation")
                part = keys[start : start + d.BATCH]
                results = prior_gpu.test_batch(
                    net, [buckets[h][0] for h in part], labels, pad
                )
                for h, v in zip(part, results, strict=True):
                    ids, pair = buckets[h]
                    data[h] = [len(ids), *(float(v[labels.index(x)]) for x in pair)]
            sealed(
                file,
                dict(protocol=settings, index=i, table=data, hash=value_digest(data)),
            )
        rows = validate(load(file), settings, i, keys)
        need(all(rows[h][0] == len(buckets[h][0]) for h in keys), "prompt length")
        files.append(digest(file))
        print("PART", tag, i + 1, len(order) // d.CHUNK, flush=True)
    need(value_digest(lookup) == meta["models"][str(lane)]["lookup"], "mapping")
    h = sealed(
        LOG / tag / "frozen.json", dict(protocol=settings, lookup=lookup, files=files)
    )
    print("FINISHED", tag, len(order), h, flush=True)


def read(lane, tag, cs, meta):
    lock = load(LOG / tag / "frozen.json")
    expect = meta["models"][str(lane)]
    settings = binding(lane, tag)
    need(
        lock["protocol"] == settings
        and value_digest(lock["lookup"]) == expect["lookup"]
        and len(lock["files"]) * d.CHUNK == expect["distinct"],
        "model seal",
    )
    table = {}
    for i, h in enumerate(lock["files"]):
        file = path(tag, i)
        need(digest(file) == h, "chunk digest")
        records = validate(load(file), settings, i)
        need(not table.keys() & records.keys(), "chunk partition")
        table.update(records)
    lookup = lock["lookup"]
    need(
        set(lookup) == {c["id"] for c in cs}
        and all(set(r) == set(d.QUERY) for r in lookup.values())
        and set(table) == {h for row in lookup.values() for h in row.values()},
        "prompts",
    )
    return dict(lookup=lookup, table=table)


def run(lane, end):
    import torch

    d.panel.b.STOP = end
    with worker_lock(ROOT / "gpu.lock"):
        need(
            all(
                os.environ.get(k) == "1"
                for k in (
                    "HF_HUB_OFFLINE",
                    "HF_DATASETS_OFFLINE",
                    "TRANSFORMERS_OFFLINE",
                )
            ),
            "offline",
        )
        meta, cs = d.inputs()
        pending = []
        for tag in d.LANES[lane]:
            (LOG / tag).mkdir(parents=True, exist_ok=True)
            if (LOG / tag / "frozen.json").exists():
                read(lane, tag, cs, meta)
                print("CHECKED", tag, flush=True)
            else:
                pending.append(tag)
        if not pending:
            return
        root, ident = d.model(lane)
        torch.set_num_threads(1)
        torch.manual_seed(17)
        dev = torch.cuda.get_device_properties(0)
        need(
            "H200" in dev.name
            and dev.total_memory > 100 * 2**30
            and torch.cuda.is_bf16_supported(),
            "device",
        )
        v = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        need(float((v @ v).mean()) == 8, "bf16")
        print("DEVICE", lane, dev.name, dev.total_memory, torch.__version__, flush=True)
        net, tok, engine = inference.infer.allocate(lane, root)
        net.eval()
        net.gradient_checkpointing_disable()
        batches = d.encoding(tok, cs)
        need(
            dict(model=ident, **d.spec(batches)) == meta["models"][str(lane)],
            "same tokenizer",
        )
        if lane == 71:
            up = [v for k, v in engine.params.items() if k.endswith(".b")]
            need(
                len(up) * 2 == len(engine.params) > 0
                and all(torch.count_nonzero(v).item() == 0 for v in up),
                "zero adapter",
            )
        else:
            need(engine is None, "base checkpoint")
        for tag in pending:
            if tag == "fresh":
                engine.restore(
                    torch.load(
                        d.old.prior.model(tag)[1], map_location="cpu", weights_only=True
                    )
                )
            score(tag, lane, batches, net, tok, end, meta)
            read(lane, tag, cs, meta)


def pack():
    with worker_lock(ROOT / "pack.lock"):
        meta, cs = d.inputs()
        data, refs = {}, {}
        for lane, tags in d.LANES.items():
            for tag in tags:
                data[tag] = read(lane, tag, cs, meta)
                refs[tag] = dict(
                    frozen=digest(LOG / tag / "frozen.json"),
                    entries=value_digest(data[tag]),
                    protocol=binding(lane, tag),
                )
        if not RAW.exists():
            tmp = RAW.with_suffix(".part")
            tmp.write_bytes(
                gzip.compress(
                    json.dumps(data, sort_keys=True).encode(), compresslevel=3, mtime=0
                )
            )
            tmp.replace(RAW)
        need(json.loads(gzip.decompress(RAW.read_bytes())) == data, "payload")
        sealed(SOURCES, dict(panel=digest(d.LOCK), files=refs, payload=digest(RAW)))
        for file in (d.LOCK, d.QUESTIONS, SOURCES, RAW):
            print(file.name, file.stat().st_size, digest(file), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "status":
        for t in d.TAGS:
            print(
                t,
                len(list((LOG / t).glob("[0-9]*.json"))),
                "sealed",
                (LOG / t / "frozen.json").exists(),
            )
    elif sys.argv[1] == "pack":
        pack()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
