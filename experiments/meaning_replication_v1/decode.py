"""Four resumable shards. Each has half of every graph cell and no reference data."""

import gzip
import json
import os
import sys
import time

from .design import (
    LOCK,
    PARTS,
    ROOT,
    W,
    digest,
    inputs,
    load,
    original,
    panel,
    require,
    sealed,
    value_digest,
    worker_lock,
)

rawfile = ROOT / "raw.json.gz"
manifest = ROOT / "sources.json"
frozen = original.prev.frozen


def setup(key):
    require(key in PARTS, "part")
    return dict(
        part=key,
        tag=key[:-1],
        adapter=original.WRITERS[key[:-1]],
        batch=16,
        panel=digest(LOCK),
    )


def run(key, end):
    import torch

    cfg = setup(key)
    t, part = key[:-1], int(key[-1])
    folder = ROOT / key
    require(
        all(
            os.getenv(k) == "1"
            for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")
        ),
        "offline",
    )
    require(time.time() + 30 < end, "deadline")
    panel.b.STOP = end
    with worker_lock(folder / "gpu.lock"):
        h, _, cs = inputs()
        cs = cs[part::2]
        if (folder / "predictions/frozen.json").is_file():
            hashes, _ = frozen.manifest(folder, cfg, cs)
            require(
                all(
                    digest(frozen.prediction(folder, c)) == hashes[c["id"]] for c in cs
                ),
                "sealed part",
            )
            print("VERIFIED", key, len(cs))
            return
        root, weight = original.model(t)
        torch.set_num_threads(1)
        torch.manual_seed(h["config"]["inference_seed"])
        dev = torch.cuda.get_device_properties(0)
        require(
            "H200" in dev.name
            and dev.total_memory > 100 * 2**30
            and torch.cuda.is_bf16_supported(),
            "H200 required",
        )
        x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        require(float((x @ x).mean()) == 8, "BF16 check")
        print("DEVICE", key, dev.name, dev.total_memory, torch.__version__, flush=True)
        net, tok, engine = original.prev.infer.allocate(71, root)
        engine.restore(torch.load(weight, map_location="cpu", weights_only=True))
        net.eval()
        net.gradient_checkpointing_disable()
        ids = [panel.preflight.encode(tok, c) for c in cs]
        require(h["encoded"][part] == value_digest(ids), "input stream")
        frozen.generate(
            folder,
            cfg,
            cs,
            ids,
            net,
            tok,
            original.prev.infer.parse,
            cfg["batch"],
            dev.name,
        )


def verify(data, meta, h, cs):
    require(set(data) == set(W) and meta["panel"] == digest(LOCK), "models")
    require(set(meta["files"]) == set(PARTS), "all shards")
    for t in W:
        require(set(data[t]) == {c["id"] for c in cs}, "all cases")
        for j in range(2):
            key = t + str(j)
            cfg = setup(key)
            hashes = {}
            for i in range(j, len(cs), 2):
                k = cs[i]["id"]
                row = data[t][k]
                require(
                    row["case_id"] == k
                    and row["settings"] == cfg
                    and row["prompt_tokens"] == h["lengths"][i]
                    and 0 < row["completion_tokens"] <= 4096,
                    "binding or usage",
                )
                hashes[k] = value_digest(row)
            require(
                value_digest(dict(settings=cfg, hashes=hashes)) == meta["files"][key],
                "shard manifest",
            )


def local():
    h, gs, cs = inputs()
    meta = load(manifest)
    require(digest(rawfile) == meta["payload"], "raw predictions")
    data = json.loads(gzip.decompress(rawfile.read_bytes()))
    verify(data, meta, h, cs)
    return gs, cs, data


def pack():
    with worker_lock(ROOT / "assembly.lock"):
        h, _, cs = inputs()
        data = {w: {} for w in W}
        meta = dict(panel=digest(LOCK), files={})
        for key in PARTS:
            folder = ROOT / key
            part = cs[int(key[-1]) :: 2]
            hashes, m = frozen.manifest(folder, setup(key), part)
            meta["files"][key] = m["predictions"]
            for c in part:
                path = frozen.prediction(folder, c)
                require(digest(path) == hashes[c["id"]], "input changed")
                data[key[:-1]][c["id"]] = load(path)
        verify(data, meta, h, cs)
        if not rawfile.exists():
            tmp = rawfile.with_suffix(".partial")
            tmp.write_bytes(
                gzip.compress(json.dumps(data, ensure_ascii=False).encode(), mtime=0)
            )
            tmp.replace(rawfile)
        require(json.loads(gzip.decompress(rawfile.read_bytes())) == data, "packed")
        meta["payload"] = digest(rawfile)
        print("PACKED", sealed(manifest, meta), meta)
        local()


if __name__ == "__main__":
    if sys.argv[1] == "status":
        for key in PARTS:
            p = ROOT / key / "predictions"
            print(
                key,
                len(list(p.glob("np*.json"))),
                "sealed",
                (p / "frozen.json").is_file(),
            )
    elif sys.argv[1] == "pack":
        pack()
    else:
        run(sys.argv[1], int(sys.argv[2]))
