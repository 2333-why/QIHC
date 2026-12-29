"""Train the common prefix once, then fork identical-order, matched-cost branches."""

import gc
import os
import sys
import time
import torch
from experiments.posttraining_v1.engine import Engine
from experiments.pbit_joint_v1.run import optimize, training_status
from experiments.blind_transfer_v1.common import require, STOP, code
from experiments.blind_transfer_v1.infer import decode, parse
from experiments.blind_transfer_v1.preflight import encode
from experiments.blind_transfer_v1.replay import sealed
from qihc.experiment_runtime.storage import (
    load,
    digest,
    save,
    worker_lock,
    value_digest,
)
from .data import (
    LOCK,
    ARMS,
    SMALL,
    LR,
    check_cases,
    paths,
    revision,
    run,
    schedule,
    trained,
    verify,
    weights,
)


def train_stage(s, stage, engine, rows, init):
    directory = trained(s, stage)
    parent = None if init is None else trained(s, init) / "adapter.pt"
    bp = None
    if parent:
        bp = torch.load(parent, map_location="cpu", weights_only=True)
        engine.restore(bp)
    if stage in ("sft", "bridge"):
        bp = None
    order = schedule(stage, s)
    binding = dict(
        data=digest(LOCK),
        code=revision(["train.py"]),
        seed=s,
        arm=stage,
        lr=LR[stage],
        parent=digest(parent) if parent else None,
        order=value_digest(order),
    )
    torch.manual_seed(s)
    engine.net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    def backward(i):
        if time.time() >= STOP - 30:
            raise TimeoutError("last safe training step")
        r = rows[i]
        y = r["ids"] + [engine.tok.eos_token_id]
        w = weights(r, stage, s)
        require(len(w) == len(y), "length")
        loss = engine.backward(r["prompt"], y, "nll", weights=w, reference=bp)
        return dict(
            case_id=r["id"],
            tokens=len(y),
            weighted_tokens=sum(x > 1 for x in w),
            loss=loss,
        )

    optimize(engine, directory, order, LR[stage], backward, binding)
    v = training_status(directory, len(order))
    require(v["passed"], "training incomplete")
    affected = (
        sum(len(rows[i]["up"]) for i in order) if stage in ("guided", "shuffle") else 0
    )
    require(v["weighted_tokens"] == affected, "weights")
    sha = digest(directory / "adapter.pt")
    sealed(directory / "complete.json", dict(binding=binding, sha=sha, status=v))
    print("TRAINED", s, stage, v["steps"], affected, sha, flush=True)
    for p in engine.params.values():
        p.grad = None
    bp = None
    gc.collect()
    torch.cuda.empty_cache()


def infer(s, a, engine, order, cache, size, device):
    p = paths(s, a)
    t = trained(s, a)
    require(digest(t / "adapter.pt") == load(t / "complete.json")["sha"], "adapter")
    cfg = dict(
        adapter=digest(t / "complete.json"),
        data=digest(LOCK),
        seed=s,
        arm=a,
        run=revision(["train.py"]),
        decode=code(["preflight.py", "infer.py"]),
    )

    def path(c):
        return p / (c["id"] + ".json")

    for c in order:
        if path(c).exists():
            require(load(path(c))["settings"] == cfg, "stale output")
    engine.restore(torch.load(t / "adapter.pt", map_location="cpu", weights_only=True))
    engine.net.eval()
    engine.net.gradient_checkpointing_disable()
    batches = [order[i : i + size] for i in range(0, len(order), size)]
    finished = 0
    while batches:
        batch = batches.pop(0)
        if time.time() >= STOP - 30:
            raise TimeoutError("last safe decode")
        if all(path(c).exists() for c in batch):
            finished += len(batch)
            continue
        items = [cache[c["id"]] for c in batch]
        split = False
        try:
            texts, tokens, sec = decode(engine.net, engine.tok, items)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
            split = True
        if split:
            gc.collect()
            torch.cuda.empty_cache()
            h = len(batch) // 2
            batches = [batch[:h], batch[h:]] + batches
            print("SPLIT", s, a, len(batch))
            continue
        for c, ids, z, n in zip(batch, items, texts, tokens, strict=True):
            if not path(c).exists():
                save(
                    path(c),
                    dict(
                        settings=cfg,
                        case_id=c["id"],
                        value=parse(c, z),
                        prompt_tokens=len(ids),
                        completion_tokens=n,
                        batch_size=len(batch),
                        seconds_per_case=sec / len(batch),
                        device=device,
                    ),
                )
        finished += len(batch)
        print(
            "DONE",
            s,
            a,
            finished,
            len(order),
            len(batch),
            max(tokens),
            round(sec, 2),
            flush=True,
        )
    hashes = {c["id"]: digest(path(c)) for c in order}
    sha = sealed(p / "frozen.json", dict(settings=cfg, hashes=hashes))
    print("FROZEN", s, a, len(order), sha, flush=True)


def main(s):
    require(os.environ.get("HF_HUB_OFFLINE") == "1", "offline")
    with worker_lock(run(s) / "worker.lock"):
        rows, cs = verify()
        check_cases(cs)
        torch.set_num_threads(1)
        torch.manual_seed(s)
        gpu = torch.cuda.get_device_properties(0)
        gib = gpu.total_memory / (2**30)
        require(gib >= 75 and torch.cuda.is_bf16_supported(), "BF16 device")
        matrix = torch.ones((8, 8), dtype=torch.bfloat16, device="cuda")
        require(float((matrix @ matrix).mean()) == 8, "BF16 matmul")
        print("DEVICE", s, gpu.name, gib, torch.__version__, flush=True)
        engine = Engine(SMALL)
        require(
            all(len(engine.prefix(r["prompt"])) == r["prefix"] for r in rows),
            "training template",
        )
        cache = {c["id"]: encode(engine.tok, c) for c in cs}
        order = sorted(cs, key=lambda c: (len(cache[c["id"]]), c["id"]))
        print("STUDENT", s, "params", sum(p.numel() for p in engine.params.values()))
        train_stage(s, "sft", engine, rows, None)
        train_stage(s, "bridge", engine, rows, "sft")
        for tag in ARMS:
            if tag != "sft":
                train_stage(s, tag, engine, rows, "bridge")
            infer(s, tag, engine, order, cache, 64 if gib > 100 else 32, gpu.name)
        print("COMPLETE", s)


if __name__ == "__main__":
    main(int(sys.argv[1]))
