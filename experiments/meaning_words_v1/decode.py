"""Compile repeated identical token sequences once, charging each actual prompt."""

import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

from experiments.meaning_factor_v1.decode import inference, prior_gpu
from . import design as d
from .design import ROOT, digest, load, value_digest, need, worker_lock, sealed

FOLDER = ROOT / "logits"
SOURCES = ROOT / "sources.json"
RAW = ROOT / "raw.json.gz"


def protocol(lane):
    return dict(
        panel=digest(d.LOCK),
        code=digest(Path(__file__)),
        model=digest(Path(inference.infer.__file__)),
        batch=digest(Path(prior_gpu.__file__)),
        lane=lane,
    )


def readout(lane, tag, meta, cs):
    cfg = protocol(lane)
    f = FOLDER / (tag + ".json")
    data = load(f)
    need(
        data["protocol"] == cfg and tag in d.LANES[lane] and tag == data["tag"],
        "checkpoint",
    )
    table = data["table"]
    need(
        data["digest"] == value_digest(table) and set(table) == {c["id"] for c in cs},
        "records",
    )
    unique = {}
    lookup = {}
    for k, row in table.items():
        need(set(row) == set(d.QUERY), "complete")
        lookup[k] = {}
        for mode, r in row.items():
            h = r["input"]
            need(
                len(h) == 64
                and unique.setdefault(h, r) == r
                and type(r["tokens"]) is int
                and 0 < r["tokens"] < 1024
                and len(r["logits"]) == 2
                and all(math.isfinite(v) for v in r["logits"]),
                "cache",
            )
            lookup[k][mode] = h
    expect = meta["models"][str(lane)]
    need(
        len(unique) == expect["distinct"] and value_digest(lookup) == expect["lookup"],
        "aligned",
    )
    return table


def choices(tag, lane, batches, net, tok, end):
    vocab, lookup, buckets = batches
    ordered = sorted(buckets, key=lambda j: (len(buckets[j][0]), j))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    labels = list(vocab.values())
    scored = {}
    for start in range(0, len(ordered), d.BATCH):
        need(time.time() + 30 < end, "timeout")
        keys = ordered[start : start + d.BATCH]
        result = prior_gpu.test_batch(net, [buckets[h][0] for h in keys], labels, pad)
        for h, v in zip(keys, result, strict=True):
            inputs, request = buckets[h]
            scored[h] = dict(
                input=h,
                tokens=len(inputs),
                logits=[v[labels.index(w)] for w in request],
            )
        if not start % 1024:
            print("PROGRESS", tag, start, len(ordered), flush=True)
    table = {k: {q: scored[h] for q, h in r.items()} for k, r in lookup.items()}
    out = dict(
        protocol=protocol(lane), tag=tag, table=table, digest=value_digest(table)
    )
    return sealed(FOLDER / (tag + ".json"), out)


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
        FOLDER.mkdir(exist_ok=True)
        tags = d.LANES[lane]
        pending = []
        for tag in tags:
            if (FOLDER / (tag + ".json")).is_file():
                readout(lane, tag, meta, cs)
                print("CHECKED", tag, flush=True)
            else:
                pending.append(tag)
        if not pending:
            return
        root, binding = d.model(lane)
        need(time.time() + 30 < end, "time")
        torch.set_num_threads(1)
        torch.manual_seed(17)
        dev = torch.cuda.get_device_properties(0)
        need(
            "H200" in dev.name
            and dev.total_memory > 100 * 2**30
            and torch.cuda.is_bf16_supported(),
            "gpu",
        )
        v = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        need(float((v @ v).mean()) == 8, "bf16")
        print("DEVICE", lane, dev.name, dev.total_memory, torch.__version__, flush=True)
        net, tok, engine = inference.infer.allocate(lane, root)
        net.eval()
        net.gradient_checkpointing_disable()
        batches = d.encoding(tok, cs)
        need(
            dict(model=binding, **d.spec(batches)) == meta["models"][str(lane)],
            "encoding",
        )
        if lane == 71:
            up = [v for k, v in engine.params.items() if k.endswith(".b")]
            need(
                len(up) * 2 == len(engine.params) > 0
                and all(torch.count_nonzero(v).item() == 0 for v in up),
                "base adapter",
            )
        else:
            need(engine is None, "unadapted")
        for tag in pending:
            if tag == "fresh":
                adapter = d.old.prior.model(tag)[1]
                engine.restore(
                    torch.load(adapter, map_location="cpu", weights_only=True)
                )
            sha = choices(tag, lane, batches, net, tok, end)
            readout(lane, tag, meta, cs)
            print("FINISHED", tag, len(cs) * len(d.QUERY), sha, flush=True)


def pack():
    with worker_lock(ROOT / "pack.lock"):
        meta, cs = d.inputs()
        out = {}
        ready = {}
        for lane, tags in d.LANES.items():
            for tag in tags:
                out[tag] = readout(lane, tag, meta, cs)
                ready[tag] = dict(
                    protocol=protocol(lane), digest=digest(FOLDER / (tag + ".json"))
                )
        if not RAW.exists():
            tmp = RAW.with_suffix(".part")
            tmp.write_bytes(
                gzip.compress(json.dumps(out, ensure_ascii=False).encode(), mtime=0)
            )
            tmp.replace(RAW)
        need(json.loads(gzip.decompress(RAW.read_bytes())) == out, "payload")
        sealed(SOURCES, dict(panel=digest(d.LOCK), ready=ready, payload=digest(RAW)))
        for path in (d.LOCK, d.QUESTIONS, SOURCES, RAW):
            print(path.name, path.stat().st_size, digest(path))


if __name__ == "__main__":
    if sys.argv[1] == "status":
        print("complete", [t for t in d.TAGS if (FOLDER / (t + ".json")).is_file()])
    elif sys.argv[1] == "pack":
        pack()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
