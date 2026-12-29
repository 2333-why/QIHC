"""One offline greedy decoding per named question and label."""

from pathlib import Path
import gc, sys, time
from experiments.blind_transfer_v1.infer import allocate, decode, parse
from experiments.blind_transfer_v1.preflight import lane_file, encode
from experiments.blind_transfer_v1.replay import sealed
from .common import (
    LANE,
    STOP,
    digest,
    inputs,
    code,
    file,
    folder,
    load,
    save,
    checks,
    require,
    worker_lock,
)
from .preflight import verify


def config(tag):
    return dict(check=digest(checks(tag)), code=code("infer"), tag=tag)


def gpu(t):
    import torch
    from transformers import __version__

    torch.manual_seed(17)
    torch.set_num_threads(1)
    lane = LANE[t]
    prop = torch.cuda.get_device_properties(0)
    mem = prop.total_memory / 2**30
    require(mem >= 75 and torch.cuda.is_bf16_supported(), "GPU")
    x = torch.ones(8, 8, device="cuda", dtype=torch.bfloat16)
    require(float((x @ x).mean()) == 8, "bf16")
    print("DEVICE", t, prop.name, round(mem, 1), torch.__version__, __version__)
    _, cs = inputs()
    path, b = verify(t, cs)
    require(b == load(checks(t))["binding"], "change after preflight")
    cfg = config(t)
    with worker_lock(folder(t) / "gpu.lock"):
        missing = []
        for c in cs:
            p = file(t, c)
            if not p.exists():
                missing.append(c)
                continue
            old = load(p)
            require(old["config"] == cfg and old["id"] == c["id"], "prediction binding")
        if missing:
            net, tok, engine = allocate(lane, path)
            if engine is not None:
                adapter, h = load(lane_file(lane))["binding"]["weights"][t]
                require(digest(Path(adapter)) == h, "changed adapter")
                engine.restore(
                    torch.load(adapter, map_location="cpu", weights_only=True)
                )
                net.gradient_checkpointing_disable()
                net.eval()
            cache = {c["id"]: encode(tok, c) for c in cs}
            require(
                max(map(len, cache.values())) == load(checks(t))["longest"],
                "token count",
            )
            order = sorted(cs, key=lambda c: (len(cache[c["id"]]), c["id"]))
            size = (
                (16 if mem > 100 else 4)
                if lane in (71, 74)
                else (24 if mem > 100 else 12)
            )
            batches = [order[i : i + size] for i in range(0, len(order), size)]
            count = len(cs) - len(missing)
            print("PHASE", t, len(cs), size, "resume", count)
            while batches:
                batch = batches.pop(0)
                if all(file(t, c).exists() for c in batch):
                    continue
                if time.time() > STOP - 30:
                    raise TimeoutError("cutoff")
                prompts = [cache[c["id"]] for c in batch]
                failed = False
                try:
                    texts, tokens, seconds = decode(net, tok, prompts)
                except torch.cuda.OutOfMemoryError:
                    if len(batch) == 1:
                        raise
                    failed = True
                if failed:
                    gc.collect()
                    torch.cuda.empty_cache()
                    mid = len(batch) // 2
                    batches[:0] = [batch[:mid], batch[mid:]]
                    print("SPLIT", t, len(batch), flush=True)
                    continue
                for c, ids, text, n in zip(batch, prompts, texts, tokens, strict=True):
                    p = file(t, c)
                    if p.exists():
                        continue
                    save(
                        p,
                        dict(
                            config=cfg,
                            id=c["id"],
                            value=parse(c, text),
                            prompt_tokens=len(ids),
                            completion_tokens=n,
                            batch_size=len(batch),
                            seconds_per_case=seconds / len(batch),
                            device=prop.name,
                        ),
                    )
                    count += 1
                print("DONE", t, count, len(cs), round(seconds, 1), flush=True)
        hashes = {c["id"]: digest(file(t, c)) for c in cs}
        print(
            "FROZEN",
            t,
            len(cs),
            sealed(folder(t) / "frozen.json", dict(config=cfg, hashes=hashes)),
        )


if __name__ == "__main__":
    gpu(sys.argv[1])
