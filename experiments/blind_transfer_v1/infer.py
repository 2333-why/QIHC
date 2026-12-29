"""Offline batched greedy decoding. Reference data never enters the model worker."""

import os
import sys
import time
import gc
from pathlib import Path
from qihc.modeling.active_protocol_v2 import parse_model
from qihc.modeling.generation import complete_object
from .common import (
    LANES,
    CHECKPOINTS,
    STOP,
    MAN,
    inputs,
    output,
    pred,
    require,
    code,
    digest,
    load,
    save,
    worker_lock,
    value_digest,
)
from .preflight import lane_file, model_id, encode, prompt


def parse(c, text):
    result = complete_object(text)
    raw = result if result is not None else text
    try:
        m = parse_model(
            raw, dict(question=c["question"], variable_names=c["variable_names"])
        )
        return dict(raw=raw, model=m, error=None)
    except (
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        OverflowError,
        AttributeError,
        RecursionError,
    ) as exc:
        return dict(
            raw=raw, model=None, error=type(exc).__name__ + ": " + str(exc)[:220]
        )


def decode(net, tok, items):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    width = max(map(len, items))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(items), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for j, row in enumerate(items):
        ids[j, -len(row) :] = torch.tensor(row)
        mask[j, -len(row) :] = 1

    class Done(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            if (input_ids.shape[1] - width) % 32:
                return torch.zeros(
                    input_ids.shape[0], device=input_ids.device, dtype=torch.bool
                )
            texts = tok.batch_decode(
                input_ids[:, width:].tolist(), skip_special_tokens=True
            )
            return torch.tensor(
                [complete_object(t) is not None for t in texts],
                device=input_ids.device,
                dtype=torch.bool,
            )

    start = time.monotonic()
    with torch.inference_mode():
        out = net.generate(
            input_ids=ids.cuda(),
            attention_mask=mask.cuda(),
            do_sample=False,
            use_cache=True,
            max_new_tokens=4096,
            repetition_penalty=1.0,
            pad_token_id=pad,
            stopping_criteria=StoppingCriteriaList([Done()]),
        )
    ids_out = out[:, width:].tolist()
    texts = tok.batch_decode(ids_out, skip_special_tokens=True)
    used = []
    for row in ids_out:
        i = len(row)
        while i and row[i - 1] == pad:
            i -= 1
        used.append(i)
    return texts, used, time.monotonic() - start


def allocate(lane, path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if lane == 71:
        from experiments.posttraining_v1.engine import Engine

        engine = Engine(path)
        return engine.net.eval(), engine.tok, engine
    if lane == 74:
        from transformers import Gemma3ForConditionalGeneration as Loader
    else:
        Loader = AutoModelForCausalLM
    net = Loader.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return net.eval(), tok, None


def lane_run(lane):
    import torch
    from transformers import __version__

    torch.manual_seed(17)
    torch.set_num_threads(1)
    prop = torch.cuda.get_device_properties(0)
    gib = prop.total_memory / 2**30
    require(gib >= 75 and torch.cuda.is_bf16_supported(), "GPU requirement")
    with torch.inference_mode():
        x = torch.ones(8, 8, dtype=torch.bfloat16, device="cuda")
        require(float((x @ x).mean()) == 8, "bf16 preflight")
    print(
        "DEVICE",
        lane,
        prop.name,
        round(gib, 1),
        torch.__version__,
        __version__,
        flush=True,
    )
    _, cs = inputs()
    check = load(lane_file(lane))["binding"]
    require(
        check["inputs"] == digest(MAN) and check["template"] == code(["preflight.py"]),
        "input revision",
    )
    require(
        check["prompts"] == value_digest([prompt(c) for c in cs]), "prompt revision"
    )
    root = CHECKPOINTS[LANES[lane][0]]
    require(model_id(root) == check["model"], "model change")
    current = code(["infer.py"])
    settings = dict(
        code=current, man=digest(MAN), lane=lane, config=digest(lane_file(lane))
    )
    need = [tag for tag in LANES[lane] if not (output(tag) / "frozen.json").exists()]
    if not need:
        print("COMPLETE", lane)
        return
    net, tok, engine = allocate(lane, root)
    initial = engine.snapshot() if engine is not None else None
    if engine is not None:
        net.gradient_checkpointing_disable()
    cache = {c["id"]: encode(tok, c) for c in cs}
    ordered = sorted(cs, key=lambda c: (len(cache[c["id"]]), c["id"]))
    size = (16 if gib > 100 else 4) if lane in (71, 74, 75) else 24
    for tag in need:
        if time.time() >= STOP - 30:
            raise TimeoutError("cutoff")
        if engine is not None:
            if tag == "base":
                engine.restore(initial)
            else:
                path, locked = check["weights"][tag]
                require(digest(Path(path)) == locked, "adapter")
                engine.restore(torch.load(path, map_location="cpu", weights_only=True))
            net.eval()
        cfg = dict(**settings, tag=tag)
        with worker_lock(output(tag) / "worker.lock"):
            for c in cs:
                p = pred(tag, c)
                if p.exists():
                    require(load(p)["settings"] == cfg, "revision " + c["id"])
            print("PHASE", tag, len(cs), size, flush=True)
            batches = [ordered[i : i + size] for i in range(0, len(ordered), size)]
            count = 0
            while batches:
                batch = batches.pop(0)
                if all(pred(tag, c).exists() for c in batch):
                    count += len(batch)
                    continue
                if time.time() >= STOP - 30:
                    raise TimeoutError("cutoff")
                rows = [cache[c["id"]] for c in batch]
                oom = False
                try:
                    texts, tokens, seconds = decode(net, tok, rows)
                except torch.cuda.OutOfMemoryError:
                    if len(batch) == 1:
                        raise
                    oom = True
                if oom:
                    gc.collect()
                    torch.cuda.empty_cache()
                    half = len(batch) // 2
                    batches = [batch[:half], batch[half:]] + batches
                    print("SPLIT", tag, len(batch), flush=True)
                    continue
                for c, ids, out, n in zip(batch, rows, texts, tokens, strict=True):
                    p = pred(tag, c)
                    if p.exists():
                        continue
                    val = parse(c, out)
                    save(
                        p,
                        dict(
                            settings=cfg,
                            case_id=c["id"],
                            value=val,
                            prompt_tokens=len(ids),
                            completion_tokens=n,
                            batch_size=len(batch),
                            seconds_per_case=seconds / len(batch),
                            device=prop.name,
                        ),
                    )
                count += len(batch)
                print(
                    "DONE",
                    tag,
                    count,
                    len(cs),
                    "batch",
                    len(batch),
                    "max_new",
                    max(tokens),
                    "seconds",
                    round(seconds, 2),
                    "peak_GiB",
                    round(torch.cuda.max_memory_allocated() / 2**30, 1),
                    flush=True,
                )
            hashes = {}
            for c in cs:
                p = pred(tag, c)
                require(load(p)["settings"] == cfg, "freeze")
                hashes[c["id"]] = digest(p)
            freeze = output(tag) / "frozen.json"
            save(freeze, dict(settings=cfg, hashes=hashes))
            print("FROZEN", tag, len(cs), digest(freeze), flush=True)


if __name__ == "__main__":
    import torch

    require(os.environ.get("HF_HUB_OFFLINE") == "1", "offline")
    for a in sys.argv[1:]:
        lane_run(int(a))
        gc.collect()
        torch.cuda.empty_cache()
