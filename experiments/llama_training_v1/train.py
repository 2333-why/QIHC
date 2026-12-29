"""Llama model wiring. The existing low-rank projections, losses and optimizer are shared."""

import gc
import os
import sys
import time
import torch
from qihc.modeling.backend import LocalModel
from experiments.posttraining_v1.engine import Engine, Adapter
from experiments.pbit_joint_v1.run import optimize, training_status
from experiments.blind_transfer_v1.infer import parse
from experiments.binary_language_v1.frozen import generate
from .data import (
    SEED,
    MODEL,
    LOCK,
    ARMS,
    OUT,
    blind,
    student,
    config,
    train_key,
    trained,
    folder,
    encode,
    prefix,
    load,
    digest,
    require,
    verify,
    sealed,
    value_digest,
    worker_lock,
)


class LlamaEngine(Engine):
    def __init__(self):
        self.device = "cuda:0"
        self.local = LocalModel(str(MODEL), device=self.device)
        self.net = self.local.model
        self.tok = self.local.tokenizer
        cfg = self.net.config
        require(
            cfg.model_type == "llama"
            and cfg.attention_dropout == 0
            and len(self.net.model.layers) == 32,
            "architecture",
        )
        self.net.requires_grad_(False)
        for layer in self.net.model.layers:
            attn = layer.self_attn
            for name in ("q_proj", "v_proj"):
                setattr(attn, name, Adapter(getattr(attn, name)))
        self.params = {k: v for k, v in self.net.named_parameters() if v.requires_grad}
        require(
            len(self.params) == 128
            and all(v.device.type == "cuda" for v in self.params.values()),
            "Q/V adapters",
        )

    def prefix(self, text):
        return prefix(self.tok, text)


def fit(engine, rows, a):
    out = trained(a)
    bind = train_key(a)
    ref = None
    if a != "sft":
        p = trained("sft" if a == "bridge" else "bridge") / "adapter.pt"
        ref = torch.load(p, map_location="cpu", weights_only=True)
        engine.restore(ref)
        if a == "bridge":
            ref = None
    order = student.schedule(a, SEED)
    torch.manual_seed(SEED)
    engine.net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    def loss(i):
        if time.time() >= blind.STOP - 30:
            raise TimeoutError("cutoff")
        r = rows[i]
        y = r["ids"] + [engine.tok.eos_token_id]
        w = student.weights(r, a, SEED)
        require(len(y) == len(w) and w[-1] == 1, "answer alignment")
        result = engine.backward(r["prompt"], y, "nll", weights=w, reference=ref)
        return dict(
            case_id=r["id"],
            tokens=len(y),
            weighted_tokens=sum(v > 1 for v in w),
            loss=result,
        )

    optimize(engine, out, order, student.LR[a], loss, bind)
    v = training_status(out, len(order))
    total = sum(len(rows[i]["up"]) for i in order) if a == "guided" else 0
    require(v["passed"] and v["weighted_tokens"] == total, "expected supervision")
    sha = digest(out / "adapter.pt")
    sealed(out / "complete.json", dict(binding=bind, sha=sha, status=v))
    print("TRAINED", a, v["steps"], total, sha, flush=True)
    for p in engine.params.values():
        p.grad = None
    del ref
    gc.collect()
    torch.cuda.empty_cache()


def main(s):
    require(s == SEED and os.environ.get("HF_HUB_OFFLINE") == "1", "offline fixed seed")
    with worker_lock(OUT / "worker.lock"):
        rows, cs = verify()
        torch.set_num_threads(1)
        torch.manual_seed(SEED)
        gpu = torch.cuda.get_device_properties(0)
        gib = gpu.total_memory / 2**30
        require(gib >= 75 and torch.cuda.is_bf16_supported(), "BF16 device")
        x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        require(float((x @ x).mean()) == 8, "matmul")
        print("DEVICE", gpu.name, gib, torch.__version__, flush=True)
        engine = LlamaEngine()
        require(
            all(len(engine.prefix(r["prompt"])) == r["prefix"] for r in rows),
            "training tokens",
        )
        ids = [encode(engine.tok, c) for c in cs]
        require(value_digest(ids) == load(LOCK)["prompts"], "evaluation tokens")
        print("LORA", sum(p.numel() for p in engine.params.values()), flush=True)
        for a in ("sft", "bridge"):
            fit(engine, rows, a)
        for a in ARMS:
            if a != "sft":
                fit(engine, rows, a)
            cfg = config(a)
            engine.restore(
                torch.load(
                    trained(a) / "adapter.pt", map_location="cpu", weights_only=True
                )
            )
            engine.net.eval()
            engine.net.gradient_checkpointing_disable()
            generate(
                folder(a),
                cfg,
                cs,
                ids,
                engine.net,
                engine.tok,
                parse,
                48 if gib > 100 else 24,
                gpu.name,
            )
        print("COMPLETE", s)


if __name__ == "__main__":
    main(int(sys.argv[1]))
