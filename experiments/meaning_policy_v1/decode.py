"""Offline forward passes on the fixed prompt table. Resume from complete blocks."""

import gzip
import json
import math
import os
from pathlib import Path
import sys
import time

from experiments.meaning_scope_v1.decode import inference, prior_gpu
from . import design as d
from .design import ROOT, need, digest, value_digest, load, sealed, worker_lock

OUT = ROOT / "chunks"
RAW = ROOT / "raw.json.gz"
SOURCES = ROOT / "sources.json"


def bind(lane, tag):
    need(tag in d.LANES[lane], "model")
    return dict(
        lane=lane,
        tag=tag,
        panel=digest(d.LOCK),
        modules=[
            digest(Path(m))
            for m in (__file__, prior_gpu.__file__, inference.infer.__file__)
        ],
    )


def path(tag, i):
    return OUT / tag / f"{i:03d}.json"


def check(data, spec, idx):
    need(
        data["spec"] == spec
        and data["index"] == idx
        and data["sha"] == value_digest(data["table"]),
        "part binding",
    )
    need(len(data["table"]) == d.CHUNK, "chunk")
    for h, v in data["table"].items():
        need(
            len(h) == 64
            and len(v) == 3
            and type(v[0]) is int
            and 0 < v[0] < 1024
            and all(map(math.isfinite, v)),
            "logits",
        )
    return data["table"]


def verify(tag, lane, meta, cs):
    frozen = load(OUT / tag / "frozen.json")
    spec = bind(lane, tag)
    m = meta["models"][str(lane)]
    links = frozen["lookup"]
    need(
        spec == frozen["spec"]
        and len(frozen["hashes"]) * d.CHUNK == m["distinct"]
        and set(links) == {r["id"] for r in cs}
        and value_digest(links) == m["lookup"],
        "ledger",
    )
    tab = {}
    for i, h in enumerate(frozen["hashes"]):
        file = path(tag, i)
        need(digest(file) == h, "part")
        v = check(load(file), spec, i)
        need(not tab.keys() & v.keys(), "unique")
        tab.update(v)
    need(
        len(tab) == d.N
        and set(tab) == {h for l in links.values() for h in l.values()}
        and max(a[0] for a in tab.values()) == m["max_tokens"],
        "all logits",
    )
    return dict(lookup=links, table=tab)


def score(lane, tag, encoded, net, pad, end):
    spec = bind(lane, tag)
    vocab, lookup, buckets = encoded
    labels = list(vocab.values())
    keys = sorted(buckets)
    hashes = []
    for start in range(0, d.N, d.CHUNK):
        i = start // d.CHUNK
        file = path(tag, i)
        subset = keys[start : start + d.CHUNK]
        if not file.exists():
            table = {}
            for at in range(0, len(subset), d.BATCH):
                need(time.time() + 40 < end, "resume on next job")
                ks = subset[at : at + d.BATCH]
                scores = prior_gpu.test_batch(
                    net, [buckets[h][0] for h in ks], labels, pad
                )
                for h, v in zip(ks, scores, strict=True):
                    ids, pair = buckets[h]
                    table[h] = [len(ids), *(float(v[labels.index(t)]) for t in pair)]
            sealed(file, dict(spec=spec, index=i, table=table, sha=value_digest(table)))
        table = check(load(file), spec, i)
        need(
            list(table) == subset
            and all(v[0] == len(buckets[h][0]) for h, v in table.items()),
            "prompt order",
        )
        hashes.append(digest(file))
        print("PART", tag, i + 1, d.N // d.CHUNK, flush=True)
    sealed(OUT / tag / "frozen.json", dict(spec=spec, lookup=lookup, hashes=hashes))


def run(lane, end):
    import torch

    d.panel.b.STOP = end
    with worker_lock(ROOT / "gpu.lock"):
        need(
            all(
                os.environ.get(key) == "1"
                for key in (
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
            (OUT / tag).mkdir(exist_ok=True, parents=True)
            if (OUT / tag / "frozen.json").is_file():
                verify(tag, lane, meta, cs)
                print("CHECKED", tag, flush=True)
            else:
                pending.append(tag)
        if not pending:
            return
        torch.set_num_threads(1)
        torch.manual_seed(17)
        dev = torch.cuda.get_device_properties(0)
        need(
            "H200" in dev.name
            and dev.total_memory > 100 * 2**30
            and torch.cuda.is_bf16_supported(),
            "device",
        )
        x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        need(float((x @ x).mean()) == 8, "bfloat16")
        print("DEVICE", lane, dev.name, dev.total_memory, torch.__version__, flush=True)
        root, ident = d.model(lane)
        net, tok, engine = inference.infer.allocate(lane, root)
        net.eval()
        net.gradient_checkpointing_disable()
        data = d.encode(tok, cs)
        need(
            dict(model=ident, **d.prev.spec(data)) == meta["models"][str(lane)],
            "tokenization",
        )
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        if lane == 71:
            b = [v for k, v in engine.params.items() if k.endswith(".b")]
            need(
                2 * len(b) == len(engine.params) > 0
                and all(torch.count_nonzero(v).item() == 0 for v in b),
                "zero base adapter",
            )
        else:
            need(engine is None, "unadapted")
        for tag in pending:
            if tag == "fresh":
                engine.restore(
                    torch.load(
                        d.old.prior.model(tag)[1], map_location="cpu", weights_only=True
                    )
                )
            score(lane, tag, data, net, pad, end)
            verify(tag, lane, meta, cs)
            print("FINISHED", tag, d.N, digest(OUT / tag / "frozen.json"), flush=True)


def pack():
    with worker_lock(ROOT / "pack.lock"):
        meta, cs = d.inputs()
        data, files = {}, {}
        for lane, tags in d.LANES.items():
            for tag in tags:
                data[tag] = verify(tag, lane, meta, cs)
                files[tag] = dict(
                    frozen=digest(OUT / tag / "frozen.json"),
                    spec=bind(lane, tag),
                    entries=value_digest(data[tag]),
                )
        if not RAW.is_file():
            tmp = RAW.with_suffix(".part")
            tmp.write_bytes(
                gzip.compress(
                    json.dumps(data, allow_nan=False).encode(), compresslevel=3, mtime=0
                )
            )
            tmp.replace(RAW)
        need(json.loads(gzip.decompress(RAW.read_bytes())) == data, "payload")
        sealed(SOURCES, dict(panel=digest(d.LOCK), files=files, payload=digest(RAW)))
        for f in (d.LOCK, d.BANK, SOURCES, RAW):
            print(f.name, f.stat().st_size, digest(f), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "status":
        for t in d.TAGS:
            print(
                t,
                len(list((OUT / t).glob("[0-9]*.json"))),
                "sealed",
                (OUT / t / "frozen.json").exists(),
            )
    elif sys.argv[1] == "pack":
        pack()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
