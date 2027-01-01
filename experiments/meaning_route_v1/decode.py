"""Reuse the frozen two-choice decoder. This job never accesses any optimization result."""

import gzip
import json
import os
from pathlib import Path
import sys
import time

from experiments.meaning_factor_v1 import decode as parent
from experiments.meaning_factor_v1.decode import inference, prior_gpu
from . import design as d
from .design import ROOT, TAGS, digest, load, value_digest, need, worker_lock, sealed

FOLDER = ROOT / "logits"
READY = FOLDER / "ready.json"
SOURCES = ROOT / "sources.json"
RAW = ROOT / "raw.json.gz"


def protocol():
    return dict(
        panel=digest(d.LOCK),
        code=digest(Path(__file__)),
        model=digest(Path(inference.infer.__file__)),
        batch=digest(Path(prior_gpu.__file__)),
        decoder=digest(Path(parent.__file__)),
        batch_size=d.BATCH,
    )


def verify(cases):
    r = load(READY)
    cfg = protocol()
    need(
        r["cfg"] == cfg and len(cases) == 2 * d.N and set(r["hashes"]) == set(TAGS),
        "version",
    )
    tables = {}
    for tag in TAGS:
        p = FOLDER / (tag + ".json")
        need(digest(p) == r["hashes"][tag], "sealed results")
        tables[tag] = parent.read_choices(p, tag, cfg, cases)
    return tables


def run(end):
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
        man, _, _, cases = d.inputs()
        cfg = protocol()
        if READY.exists():
            verify(cases)
            print("COMPLETE", digest(READY))
            return
        need(time.time() + 30 < end, "time")
        torch.set_num_threads(1)
        torch.manual_seed(17)
        device = torch.cuda.get_device_properties(0)
        need(
            "H200" in device.name
            and device.total_memory > 100 * 2**30
            and torch.cuda.is_bf16_supported(),
            "gpu",
        )
        v = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        need(float((v @ v).mean()) == 8, "BF16")
        print("DEVICE", device.name, device.total_memory, torch.__version__, flush=True)
        root, adapter = d.prior.prior.model("fresh")
        net, tok, engine = inference.infer.allocate(71, root)
        net.eval()
        net.gradient_checkpointing_disable()
        vocab, batches = d.encode(tok, cases)
        need(
            vocab == man["vocab"] and value_digest(batches) == man["encoded"],
            "tokenizer",
        )
        up = [v for k, v in engine.params.items() if k.endswith(".b")]
        need(
            len(up) * 2 == len(engine.params) > 0
            and all(torch.count_nonzero(v).item() == 0 for v in up),
            "adapter",
        )
        hashes = {}
        FOLDER.mkdir(exist_ok=True)
        for tag in TAGS:
            if tag == "fresh":
                engine.restore(
                    torch.load(adapter, map_location="cpu", weights_only=True)
                )
            hashes[tag] = parent.choices(
                FOLDER, tag, cfg, cases, vocab, batches, net, tok, end
            )
            print("FINISHED", tag, len(cases) * len(d.QUERY), hashes[tag], flush=True)
        print("SEALED", sealed(READY, dict(cfg=cfg, hashes=hashes)))
        verify(cases)


def pack():
    with worker_lock(ROOT / "pack.lock"):
        _, _, _, cases = d.inputs()
        out = verify(cases)
        if not RAW.exists():
            tmp = RAW.with_suffix(".part")
            tmp.write_bytes(
                gzip.compress(json.dumps(out, ensure_ascii=False).encode(), mtime=0)
            )
            tmp.replace(RAW)
        need(json.loads(gzip.decompress(RAW.read_bytes())) == out, "records")
        sealed(
            SOURCES, dict(panel=digest(d.LOCK), ready=load(READY), payload=digest(RAW))
        )
        for p in (d.LOCK, d.CABLES, d.QUESTIONS, SOURCES, RAW):
            print(p.name, p.stat().st_size, digest(p))


if __name__ == "__main__":
    if sys.argv[1] == "status":
        print(
            "readouts",
            sum((FOLDER / (t + ".json")).is_file() for t in TAGS),
            "of",
            len(TAGS),
            "frozen",
            READY.exists(),
        )
    elif sys.argv[1] == "pack":
        pack()
    else:
        run(int(sys.argv[1]))
