"""Greedy generation with one context and an exact response grammar per request."""

from pathlib import Path
import gzip
import json
import os
import time
import sys

from experiments.meaning_factor_v1.decode import inference
from . import design as d
from .design import (
    TOKENS,
    ROOT,
    LOCK,
    LIMIT,
    BATCH,
    TAGS,
    N,
    MODES,
    need,
    digest,
    value_digest,
    load,
    worker_lock,
    sealed,
    tail,
)

SOURCES = ROOT / "sources.json"
PAYLOAD = ROOT / "answers.json.gz"


class Control:
    """Leave binary positions to the model. A row may finish earlier than its neighbors."""

    def __init__(self, width, n, allowances, reason, eos, device):
        import torch

        self.width = width
        self.reason = reason
        self.suffix = torch.tensor(tail(n, reason), device=device)
        self.limit = torch.tensor(allowances, device=device) - len(self.suffix)
        need(
            bool((self.limit >= (2 if reason else 0)).all().item()), "room for choices"
        )
        self.closes = torch.full_like(self.limit, -1 if reason else 0)
        self.eos = sorted(set([TOKENS["stop"], *eos]))
        self.low = torch.arange(len(allowances), device=device)
        self.calls = 0

    def __call__(self, input_ids, scores):
        import torch

        j = input_ids.shape[1] - self.width
        need(j == self.calls, "one step per position")
        self.calls += 1
        if self.reason and j < 2:
            scores.fill_(-float("inf"))
            scores[:, TOKENS["start" if j == 0 else "line"]] = 0.0
            return scores
        if self.reason:
            winner = scores.argmax(dim=1)
            terminate = self.limit <= j
            for code in self.eos:
                terminate = terminate | (winner == code)
            self.closes = torch.where((self.closes < 0) & terminate, j, self.closes)
        slot = self.suffix[(j - self.closes).clamp(0, len(self.suffix) - 1)]
        bit = torch.where(
            scores[:, TOKENS["one"]] > scores[:, TOKENS["zero"]],
            TOKENS["one"],
            TOKENS["zero"],
        )
        forced = torch.where(slot < 0, bit, slot)
        # Per-row masking keeps the unmodified scores while the row is working.
        active = self.closes >= 0
        prev = scores[self.low, forced]
        scores.masked_fill_(active[:, None], -float("inf"))
        scores[self.low, forced] = torch.where(active, 0.0, prev)
        return scores

    def done(self, input_ids):
        n = input_ids.shape[1] - self.width
        return (self.closes >= 0) & (self.closes + len(self.suffix) <= n)


def decode(net, tok, inputs, n, allowances, mode):
    import torch
    from transformers import LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

    width = max(map(len, inputs))
    pad = tok.pad_token_id
    ids = torch.full((len(inputs), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, t in enumerate(inputs):
        ids[i, -len(t) :] = torch.tensor(t)
        mask[i, -len(t) :] = 1
    ids = ids.cuda()
    mask = mask.cuda()
    eos = net.generation_config.eos_token_id
    ends = list(eos) if isinstance(eos, (tuple, list)) else [int(eos)]
    cfg = Control(
        width,
        n,
        allowances,
        mode == "reason",
        [*ends, pad, tok.eos_token_id],
        ids.device,
    )

    class Complete(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return cfg.done(input_ids)

    with torch.inference_mode():
        y = net.generate(
            input_ids=ids,
            attention_mask=mask,
            do_sample=False,
            num_beams=1,
            max_new_tokens=(
                max(allowances) if mode == "reason" else len(tail(n, False))
            ),
            repetition_penalty=1.0,
            use_cache=True,
            pad_token_id=pad,
            logits_processor=LogitsProcessorList([cfg]),
            stopping_criteria=StoppingCriteriaList([Complete()]),
        )
    need(bool(cfg.done(y).all().item()), "generation completed")
    out = []
    for tokens, limit in zip(y[:, width:].tolist(), allowances, strict=True):
        result = d.parse(tokens, n, mode == "reason", limit)
        need(all(t == pad for t in tokens[result["output"] :]), "padding")
        out.append(result)
    return out


def setup(j):
    need(j in (0, 1), "job")
    return dict(
        panel=digest(LOCK),
        shard=j,
        decoder=digest(Path(__file__)),
        model=digest(Path(inference.infer.__file__)),
    )


def batches(spec, j):
    for tag in TAGS:
        for mode in MODES:
            for n in (15, 21, 27):
                keys = sorted(
                    [k for k, v in spec.items() if v["n"] == n and v["shard"] == j],
                    key=lambda k: (spec[k]["cost"], k),
                )
                need(len(keys) == N // 3, "shard")
                for p in range(0, len(keys), BATCH):
                    yield tag, mode, keys[p : p + BATCH]


def path(j, tag, mode, k):
    return ROOT / str(j) / tag / mode / (k + ".json")


def read(f, cfg, tag, mode, k, spec):
    r = load(f)
    need(
        r["config"] == cfg
        and (r["tag"], r["mode"], r["id"]) == (tag, mode, k)
        and r["hash"] == value_digest(r["answer"]),
        "row binding",
    )
    d.verify(r["answer"], spec[k], mode)
    return r


def run(j, end):
    import torch

    cfg = setup(j)
    directory = ROOT / str(j)
    with worker_lock(directory / "gpu.lock"):
        need(
            all(
                os.environ.get(k) == "1"
                for k in [
                    "HF_HUB_OFFLINE",
                    "TRANSFORMERS_OFFLINE",
                    "HF_DATASETS_OFFLINE",
                ]
            ),
            "offline",
        )
        man, spec = d.manifest()
        if (directory / "ready.json").exists():
            validate(j, spec)
            print("COMPLETE", j)
            return
        _, cs = d.inputs()
        torch.set_num_threads(1)
        torch.manual_seed(17)
        device = torch.cuda.get_device_properties(0)
        need(
            "H200" in device.name
            and device.total_memory > 100 * 2**30
            and torch.cuda.is_bf16_supported(),
            "hardware",
        )
        x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        need(float((x @ x).mean()) == 8, "BF16")
        print("DEVICE", device.name, device.total_memory, torch.__version__, flush=True)
        root, weights = d.prior.model("fresh")
        net, tok, engine = inference.infer.allocate(71, root)
        net.eval()
        net.gradient_checkpointing_disable()
        ids, calc = d.encode(tok, cs)
        need(value_digest(ids) == man["encoded"] and calc == spec, "same prompts")
        up = [v for k, v in engine.params.items() if k.endswith(".b")]
        need(
            len(up) * 2 == len(engine.params) > 0
            and all(torch.count_nonzero(v).item() == 0 for v in up),
            "base",
        )
        previous = "base"
        files = {}
        for tag, mode, batch in batches(spec, j):
            need(time.time() + 10 < end, "timeout")
            if tag != previous:
                need(tag == "fresh", "load sequence")
                engine.restore(
                    torch.load(weights, map_location="cpu", weights_only=True)
                )
                previous = tag
            if not all(path(j, tag, mode, k).exists() for k in batch):
                # Repeat the complete incomplete batch so padding is identical on resumption.
                prompts = [ids[k][MODES.index(mode)] for k in batch]
                budgets = [spec[k]["cost"] - len(p) for k, p in zip(batch, prompts)]
                results = decode(net, tok, prompts, spec[batch[0]]["n"], budgets, mode)
                for k, q, r in zip(batch, prompts, results, strict=True):
                    v = dict(prompt=len(q), cost=spec[k]["cost"], **r)
                    d.verify(v, spec[k], mode)
                    f = path(j, tag, mode, k)
                    sealed(
                        f,
                        dict(
                            config=cfg,
                            tag=tag,
                            mode=mode,
                            id=k,
                            answer=v,
                            hash=value_digest(v),
                        ),
                    )
            for k in batch:
                f = path(j, tag, mode, k)
                read(f, cfg, tag, mode, k, spec)
                files[f.relative_to(directory).as_posix()] = digest(f)
            print("PROGRESS", tag, mode, len(files), N * 4, flush=True)
        need(len(files) == N * 4, "all requests")
        print(
            "DONE", j, sealed(directory / "ready.json", dict(config=cfg, files=files))
        )


def validate(j, spec):
    cfg = setup(j)
    folder = ROOT / str(j)
    m = load(folder / "ready.json")
    need(m["config"] == cfg and len(m["files"]) == 4 * N, "job lock")
    data = {}
    for tag, mode, batch in batches(spec, j):
        for k in batch:
            f = path(j, tag, mode, k)
            key = f.relative_to(folder).as_posix()
            row = read(f, cfg, tag, mode, k, spec)
            need(value_digest(row) == digest(f) == m["files"][key], "integrity")
            data[key] = row["answer"]
    return data


def pack():
    with worker_lock(ROOT / "pack.lock"):
        man, spec = d.manifest()
        payload = {}
        jobs = {}
        for j in (0, 1):
            payload[str(j)] = validate(j, spec)
            jobs[str(j)] = digest(ROOT / str(j) / "ready.json")
        if not PAYLOAD.is_file():
            partial = PAYLOAD.with_suffix(".part")
            partial.write_bytes(gzip.compress(json.dumps(payload).encode(), mtime=0))
            partial.replace(PAYLOAD)
        need(json.loads(gzip.decompress(PAYLOAD.read_bytes())) == payload, "round-trip")
        sealed(SOURCES, dict(panel=digest(LOCK), jobs=jobs, payload=digest(PAYLOAD)))
        for f in (LOCK, LIMIT, SOURCES, PAYLOAD):
            print(f.name, f.stat().st_size, digest(f))


def status():
    for j in (0, 1):
        folder = ROOT / str(j)
        print(
            j,
            "answers",
            len(list(folder.glob("*/*/p*.json"))),
            "of",
            N * 4,
            "sealed",
            (folder / "ready.json").is_file(),
        )


if __name__ == "__main__":
    if sys.argv[1] == "status":
        status()
    elif sys.argv[1] == "pack":
        pack()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
