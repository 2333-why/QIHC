"""Freeze the two-choice scores before generating the full program comparison."""

from pathlib import Path
import gzip
import json
import os
import math
import sys
import time

from experiments.meaning_pair_v1 import decode as prior_gpu
from experiments.meaning_pair_v1.design import prev as inference
from .design import (
    LOCK,
    ROOT,
    BATCH,
    QUERY,
    TAGS,
    N,
    LEXICON,
    panel,
    prior,
    inputs,
    encode,
    query,
    value_digest,
    digest,
    need,
    load,
    sealed,
    worker_lock,
)

PAYLOAD = ROOT / "raw.json.gz"
SOURCES = ROOT / "sources.json"


def protocol(j):
    need(j in (0, 1), "shard")
    return dict(
        panel=digest(LOCK),
        code=digest(Path(__file__)),
        model=digest(Path(inference.infer.__file__)),
        batching=digest(Path(prior_gpu.__file__)),
        decoder=digest(Path(inference.frozen.__file__)),
        job=j,
        batch=BATCH,
    )


def check(table, cases):
    need(set(table) == {c["id"] for c in cases}, "requests")
    for c in cases:
        v = table[c["id"]]
        need(set(v) == set(QUERY), "queries")
        for key, z in v.items():
            need(
                type(z["tokens"]) is int
                and 0 < z["tokens"] < 8192
                and len(z["logits"]) == 2
                and all(math.isfinite(t) for t in z["logits"]),
                "output",
            )


def choices(folder, tag, cfg, cases, vocab, batches, net, tok, end):
    file = folder / (tag + ".json")
    if file.exists():
        read_choices(file, tag, cfg, cases)
        return digest(file)
    keys = sorted(
        [(c["id"], q) for c in cases for q in QUERY],
        key=lambda u: (len(batches[u[0]][0][u[1]][0]), u),
    )
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lookup = {vocab[w]: i for i, w in enumerate(LEXICON)}
    all_ids = [vocab[w] for w in LEXICON]
    table = {c["id"]: {} for c in cases}
    for start in range(0, len(keys), BATCH):
        need(time.time() + 30 < end, "choice deadline")
        batch = keys[start : start + BATCH]
        data = [batches[k][0][mode] for k, mode in batch]
        result = prior_gpu.test_batch(net, [q[0] for q in data], all_ids, pad)
        for (k, mode), (p, labels), logits in zip(batch, data, result, strict=True):
            table[k][mode] = dict(
                tokens=len(p), logits=[logits[lookup[i]] for i in labels]
            )
        if start % 1024 == 0:
            print("PROGRESS", tag, start, len(keys), flush=True)
    check(table, cases)
    return sealed(
        file, dict(settings=cfg, tag=tag, choices=table, hash=value_digest(table))
    )


def read_choices(file, tag, cfg, cases):
    r = load(file)
    need(
        r["settings"] == cfg
        and r["tag"] == tag
        and r["hash"] == value_digest(r["choices"]),
        "choices",
    )
    check(r["choices"], cases)
    return r["choices"]


def verify(j, cases):
    folder = ROOT / str(j)
    config = protocol(j)
    h = load(folder / "ready.json")
    need(config == h["settings"] and len(cases) == N, "shard identity")
    files = h["files"]
    out = {}
    for tag in TAGS:
        path = folder / (tag + ".json")
        need(digest(path) == files[tag], "choice hash")
        out[tag] = read_choices(path, tag, config, cases)
    frozen = inference.frozen
    hashes, meta = frozen.manifest(folder, config, cases)
    need(meta["predictions"] == files["program"], "program hash")
    programs = {}
    for c in cases:
        k = c["id"]
        file = frozen.prediction(folder, c)
        r = load(file)
        need(
            r["settings"] == config
            and r["case_id"] == k
            and hashes[k] == digest(file) == value_digest(r),
            "program",
        )
        programs[k] = r
    return dict(choices=out, programs=programs)


def run(j, end):
    import torch

    panel.b.STOP = end
    cfg = protocol(j)
    folder = ROOT / str(j)
    with worker_lock(folder / "inference.lock"):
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
        man, _, cases = inputs()
        selected = [c for c in cases if c["shard"] == j]
        need(len(selected) == N and end > time.time() + 30, "shard length")
        if (folder / "ready.json").exists():
            verify(j, selected)
            print("COMPLETE", j)
            return
        torch.set_num_threads(1)
        torch.manual_seed(17)
        device = torch.cuda.get_device_properties(0)
        need(
            "H200" in device.name
            and device.total_memory > 100 * 2**30
            and torch.cuda.is_bf16_supported(),
            "device",
        )
        m = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        need(float((m @ m).mean()) == 8, "bf16")
        print("DEVICE", device.name, device.total_memory, torch.__version__, flush=True)
        root, adapter = prior.model("fresh")
        net, tok, engine = inference.infer.allocate(71, root)
        net.eval()
        net.gradient_checkpointing_disable()
        vocab, batches = encode(tok, cases)
        need(
            vocab == man["vocab"] and value_digest(batches) == man["encoded"],
            "tokenizer",
        )
        up = [v for k, v in engine.params.items() if k.endswith(".b")]
        need(
            len(up) * 2 == len(engine.params) > 0
            and all(torch.count_nonzero(v).item() == 0 for v in up),
            "no initial update",
        )
        files = {}
        for tag in TAGS:
            if tag == "fresh":
                engine.restore(
                    torch.load(adapter, map_location="cpu", weights_only=True)
                )
            files[tag] = choices(
                folder, tag, cfg, selected, vocab, batches, net, tok, end
            )
            print("CHOICES", tag, len(selected) * len(QUERY), files[tag], flush=True)
        inference.frozen.generate(
            folder,
            cfg,
            selected,
            [batches[c["id"]][1] for c in selected],
            net,
            tok,
            inference.infer.parse,
            BATCH,
            device.name,
        )
        files["program"] = digest(folder / "predictions/frozen.json")
        print("DONE", j, sealed(folder / "ready.json", dict(settings=cfg, files=files)))


def pack():
    with worker_lock(ROOT / "pack.lock"):
        man, _, cases = inputs()
        payload = {}
        locks = {}
        for j in (0, 1):
            selected = [c for c in cases if c["shard"] == j]
            payload[str(j)] = verify(j, selected)
            locks[str(j)] = load(ROOT / str(j) / "ready.json")
            print("VERIFIED", j, len(selected))
        if not PAYLOAD.exists():
            tmp = PAYLOAD.with_suffix(".part")
            tmp.write_bytes(
                gzip.compress(json.dumps(payload, ensure_ascii=False).encode(), mtime=0)
            )
            tmp.replace(PAYLOAD)
        need(json.loads(gzip.decompress(PAYLOAD.read_bytes())) == payload, "archive")
        sealed(SOURCES, dict(panel=digest(LOCK), runs=locks, payload=digest(PAYLOAD)))
        for path in [
            LOCK,
            ROOT / "graphs.json",
            ROOT / "questions.json",
            SOURCES,
            PAYLOAD,
        ]:
            print(path.name, path.stat().st_size, digest(path))


def status():
    for j in (0, 1):
        d = ROOT / str(j)
        print(
            j,
            "choices",
            sum((d / (t + ".json")).is_file() for t in TAGS),
            "full",
            len(list((d / "predictions").glob("p*.json"))),
            "sealed",
            (d / "ready.json").exists(),
        )


if __name__ == "__main__":
    if sys.argv[1] == "status":
        status()
    elif sys.argv[1] == "pack":
        pack()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
