"""One frozen draft followed by two separate single-token controls, on offline GPU."""

import os, sys, time
from experiments.blind_transfer_v1.infer import parse, allocate
from experiments.contract_feedback_v1.projection import project
from qihc.experiment_runtime.storage import save
from . import design as d, query
from .design import (
    OUT,
    prev,
    frozen,
    load,
    require,
    digest,
    value_digest,
    worker_lock,
    sealed,
)


def plan(c, ph):
    p = frozen.prediction(OUT, c)
    require(digest(p) == ph, "draft hash")
    v = load(p)
    require(v["settings"] == d.config() and v["case_id"] == c["id"], "draft settings")
    m = v["value"]["model"]
    base, _ = project(c["question"], m)
    z = query.conditional(c["question"], base)
    prompts = (
        {} if z is None else query.ask(c["question"].splitlines()[0], z, c["swap"])
    )
    return v, base, z, prompts


def probe_file(c):
    return OUT / "probes" / (c["id"] + ".json")


def classify(net, tok, rows, labels):
    import torch

    size = max(map(len, rows))
    require(0 < size < 1024, "probe length")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = torch.full((len(rows), size), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for j, row in enumerate(rows):
        ids[j, -len(row) :] = torch.tensor(row)
        mask[j, -len(row) :] = 1
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    start = time.monotonic()
    with torch.inference_mode():
        out = net(
            input_ids=ids.cuda(),
            attention_mask=mask.cuda(),
            position_ids=pos.cuda(),
            use_cache=False,
        )
        logits = out.logits[:, -1, labels].float().cpu()
    require(
        logits.shape == (len(rows), 2) and bool(torch.isfinite(logits).all()),
        "logit pair",
    )
    return logits.tolist(), (time.monotonic() - start) / len(rows)


def probes(net, tok, cs, h, end):
    files, key = frozen.manifest(OUT, d.config(), cs)
    options = d.options(tok)
    require(options == h["options"], "option mapping")
    pending = []
    for c in cs:
        ph = files[c["id"]]
        _, _, z, prompts = plan(c, ph)
        path = probe_file(c)
        info = dict(
            id=c["id"], prediction=ph, code=h["code"], questions=value_digest(prompts)
        )
        if path.exists():
            old = load(path)
            require(
                old["binding"] == info and set(old["responses"]) == set(prompts),
                "probe resume",
            )
        elif z is None:
            save(path, dict(binding=info, responses={}))
        else:
            pending.append((c, info, prompts))
    for start in range(0, len(pending), 16):
        if time.time() > end - 20:
            raise TimeoutError("probe cutoff")
        items = pending[start : start + 16]
        results = [{} for _ in items]
        for mode in d.LABELS:
            ids = [d.ids(tok, z[2][mode]) for z in items]
            scores, cost = classify(net, tok, ids, options[mode])
            for dest, tokens, s in zip(results, ids, scores, strict=True):
                ans = d.LABELS[mode][int(s[1] > s[0])]
                dest[mode] = dict(
                    answer=ans,
                    logits=s,
                    prompt=len(tokens),
                    tokens=1,
                    seconds=cost,
                    input_hash=value_digest(tokens),
                )
        for (c, b, _), answers in zip(items, results, strict=True):
            save(probe_file(c), dict(binding=b, responses=answers))
        print("PROBED", start + len(items), len(pending), flush=True)
    hashes = {c["id"]: digest(probe_file(c)) for c in cs}
    print(
        "SEALED",
        sealed(OUT / "probes/frozen.json", dict(key=key, hashes=hashes)),
        flush=True,
    )


def gpu(end):
    import torch

    require(
        end > time.time() + 30
        and os.environ["HF_HUB_OFFLINE"] == "1"
        and os.environ["TRANSFORMERS_OFFLINE"] == "1",
        "offline",
    )
    prev.b.STOP = end
    with worker_lock(OUT / "gpu.lock"):
        h, cs = d.inputs()
        if (OUT / "probes/frozen.json").exists():
            _, key = frozen.manifest(OUT, d.config(), cs)
            z = load(OUT / "probes/frozen.json")
            require(
                key == z["key"]
                and {c["id"]: digest(probe_file(c)) for c in cs} == z["hashes"],
                "probes",
            )
            print("ALREADY COMPLETE")
            return
        torch.set_num_threads(1)
        torch.manual_seed(17)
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
            value_digest(ids) == h["encoded"] and d.options(tok) == h["options"],
            "prompt serialization",
        )
        frozen.generate(OUT, d.config(), cs, ids, net, tok, parse, 16, dev.name)
        probes(net, tok, cs, h, end)


if __name__ == "__main__":
    gpu(int(sys.argv[1]))
