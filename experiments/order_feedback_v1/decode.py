"""Two semantic choices in both orders, without creating a second program."""

import os
import sys
import time

from experiments.contract_feedback_v1.projection import project
from experiments.semantic_check_v1 import query
from experiments.semantic_check_v1.decode import classify, allocate, parse
from experiments.binary_language_v1 import frozen
from qihc.experiment_runtime.storage import save
from . import design as d
from .design import old, prev, load, digest, require, worker_lock, value_digest, sealed


def decision(text, base):
    z = query.conditional(text, base)
    if z is None:
        return None, []
    goal = text.splitlines()[0]
    return z, [query.ask(goal, z, swap)["direct"] for swap in (False, True)]


def plan(c, ph):
    p = frozen.prediction(d.folder(c["lane"]), c)
    require(digest(p) == ph, "draft hash")
    rec = load(p)
    require(
        rec["settings"] == d.config(c["lane"]) and rec["case_id"] == c["id"],
        "draft settings",
    )
    base, _ = project(c["question"], rec["value"]["model"])
    z, prompts = decision(c["question"], base)
    return rec, base, z, prompts


def probe(c):
    return d.folder(c["lane"]) / "probes" / (c["id"] + ".json")


def binding(c, ph, code, prompts):
    return dict(id=c["id"], prediction=ph, code=code, questions=value_digest(prompts))


def process(net, tok, k, cs, h, end):
    folder = d.folder(k)
    files, key = frozen.manifest(folder, d.config(k), cs)
    require(old.options(tok)["direct"] == h["labels"], "labels")
    waiting = []
    for c in cs:
        ph = files[c["id"]]
        _, _, _, prompts = plan(c, ph)
        b = binding(c, ph, h["code"], prompts)
        path = probe(c)
        if path.is_file():
            r = load(path)
            require(r["binding"] == b and len(r["responses"]) == len(prompts), "resume")
        elif not prompts:
            save(path, dict(binding=b, responses=[]))
        else:
            waiting.append((c, b, prompts))
    for start in range(0, len(waiting), 8):
        if time.time() >= end - 20:
            raise TimeoutError("probe time")
        batch = waiting[start : start + 8]
        ids = [old.ids(tok, q) for _, _, ps in batch for q in ps]
        logits, sec = classify(net, tok, ids, h["labels"])
        answers = [
            dict(
                prompt=len(tokens),
                generated=1,
                input_hash=value_digest(tokens),
                scores=v,
                seconds=sec,
            )
            for tokens, v in zip(ids, logits, strict=True)
        ]
        for j, (c, b, _) in enumerate(batch):
            save(probe(c), dict(binding=b, responses=answers[2 * j : 2 * j + 2]))
        print("CHECKED", k, start + len(batch), len(waiting), flush=True)
    hashes = {c["id"]: digest(probe(c)) for c in cs}
    print(
        "SEALED",
        k,
        sealed(folder / "probes/frozen.json", dict(key=key, hashes=hashes)),
        flush=True,
    )


def gpu(k, end):
    import torch

    folder = d.folder(k)
    require(
        end > time.time() + 30
        and os.environ.get("HF_HUB_OFFLINE")
        == os.environ.get("TRANSFORMERS_OFFLINE")
        == "1",
        "offline",
    )
    prev.b.STOP = end
    with worker_lock(folder / "gpu.lock"):
        h, all_cases = d.inputs()
        cs = d.subset(all_cases, k)
        f = folder / "probes/frozen.json"
        if f.exists():
            _, key = frozen.manifest(folder, d.config(k), cs)
            z = load(f)
            require(
                z["key"] == key
                and z["hashes"] == {c["id"]: digest(probe(c)) for c in cs},
                "complete files",
            )
            print("ALREADY COMPLETE", k)
            return
        torch.manual_seed(17)
        torch.set_num_threads(1)
        dev = torch.cuda.get_device_properties(0)
        require(
            "H200" in dev.name
            and dev.total_memory / 2**30 > 100
            and torch.cuda.is_bf16_supported(),
            "device",
        )
        x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        require(float((x @ x).mean()) == 8, "BF16")
        print(
            "DEVICE",
            k,
            dev.name,
            round(dev.total_memory / 2**30, 1),
            torch.__version__,
            flush=True,
        )
        root, adapter = prev.model()
        net, tok, engine = allocate(71, root)
        engine.restore(torch.load(adapter, map_location="cpu", weights_only=True))
        net.eval()
        net.gradient_checkpointing_disable()
        ids = [prev.preflight.encode(tok, c) for c in cs]
        require(
            value_digest(ids) == h["encoded"][k]
            and old.options(tok)["direct"] == h["labels"],
            "prompt serialization",
        )
        frozen.generate(folder, d.config(k), cs, ids, net, tok, parse, 16, dev.name)
        process(net, tok, k, cs, h, end)


if __name__ == "__main__":
    gpu(int(sys.argv[1]), int(sys.argv[2]))
