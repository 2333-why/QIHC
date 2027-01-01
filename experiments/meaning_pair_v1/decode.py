"""One frozen backbone per shard. Infer three code choices and one unconstrained program."""

from pathlib import Path
import gzip, json, os, sys, time, math
from .design import (
    prior,
    prev,
    panel,
    digest,
    value_digest,
    worker_lock,
    load,
    sealed,
    need,
    inputs,
    ROOT,
    N,
    LOCK,
    BATCH,
    TAGS,
    encoding,
)

PAYLOAD = ROOT / "raw.json.gz"
PROVENANCE = ROOT / "sources.json"


def protocol(shard):
    need(shard in (0, 1), "job")
    return dict(
        panel=digest(LOCK),
        code=digest(Path(__file__)),
        job=shard,
        batch=BATCH,
        original=digest(Path(prev.infer.__file__)),
        decoder=digest(Path(prev.frozen.__file__)),
    )


def paths(shard, tag):
    return ROOT / str(shard) / ("choice-" + tag + ".json")


def validate_choice(v, n):
    need(
        type(v["prompt"]) is int and v["prompt"] == n and v["output"] == 1,
        "choice tokens",
    )
    a, b = v["logits"]
    need(all(math.isfinite(q) for q in (a, b)) and v["option"] == int(b > a), "choice")


def test_batch(net, ids, labels, pad):
    import torch

    width = max(map(len, ids))
    tokens = torch.full((len(ids), width), pad, dtype=torch.long)
    mask = torch.zeros_like(tokens)
    for i, r in enumerate(ids):
        tokens[i, -len(r) :] = torch.tensor(r)
        mask[i, -len(r) :] = 1
    tokens = tokens.cuda()
    mask = mask.cuda()
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    with torch.inference_mode():
        h = net.model(
            input_ids=tokens,
            attention_mask=mask,
            position_ids=pos,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state[:, -1, :]
        y = net.lm_head(h).float()
        need(y.ndim == 2 and y.size(0) == len(ids), "shape")
        return y[:, labels].tolist()


def choose(shard, cs, config, ids, labels, model, tok, tag):
    path = paths(shard, tag)
    if path.is_file():
        r = load(path)
        need(
            r["settings"] == config
            and r["tag"] == tag
            and r["hash"] == value_digest(r["choices"]),
            "choice cache",
        )
        return digest(path)
    data = {}
    keys = sorted([c["id"] for c in cs], key=lambda i: (len(ids[i][0]), i))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i in range(0, len(keys), BATCH):
        need(time.time() < panel.b.STOP - 30, "cutoff")
        batch = keys[i : i + BATCH]
        token_lists = [ids[u][0] for u in batch]
        result = test_batch(model, token_lists, labels, pad)
        for j, z in zip(batch, result, strict=True):
            data[j] = dict(
                prompt=len(ids[j][0]), output=1, option=int(z[1] > z[0]), logits=z
            )
            validate_choice(data[j], len(ids[j][0]))
    return sealed(
        path, dict(settings=config, tag=tag, choices=data, hash=value_digest(data))
    )


def run(shard, end):
    import torch

    panel.b.STOP = end
    cfg = protocol(shard)
    folder = ROOT / str(shard)
    with worker_lock(folder / "decode.lock"):
        need(
            all(
                os.environ.get(k) == "1"
                for k in (
                    "HF_HUB_OFFLINE",
                    "TRANSFORMERS_OFFLINE",
                    "HF_DATASETS_OFFLINE",
                )
            ),
            "offline",
        )
        manifest, cs = inputs()
        selected = [c for c in cs if c["shard"] == shard]
        need(len(selected) == N and end > time.time() + 30, "shard")
        if (folder / "ready.json").exists():
            verify(shard, selected)
            print("ALREADY COMPLETE", shard)
            return
        torch.set_num_threads(1)
        torch.manual_seed(manifest["inference_seed"])
        device = torch.cuda.get_device_properties(0)
        need(
            "H200" in device.name
            and device.total_memory > 100 * 2**30
            and torch.cuda.is_bf16_supported(),
            "GPU",
        )
        a = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        need(float((a @ a).mean()) == 8, "BF16")
        print(
            "DEVICE",
            device.name,
            device.total_memory,
            torch.__version__,
            shard,
            flush=True,
        )
        paths_by_tag = {t: prior.model(t) for t in TAGS[1:]}
        root = paths_by_tag["fresh"][0]
        model, tok, engine = prev.infer.allocate(71, root)
        model.eval()
        model.gradient_checkpointing_disable()
        labels, ids = encoding(tok, cs)
        need(
            labels == manifest["label_ids"]
            and value_digest(ids) == manifest["encoded"],
            "tokens",
        )
        up = [v for k, v in engine.params.items() if k.endswith(".b")]
        need(
            len(up) * 2 == len(engine.params) > 0
            and all(torch.count_nonzero(v).item() == 0 for v in up),
            "zero initial adaptation",
        )
        files = {}
        for tag in TAGS:
            if tag != "base":
                source, path = paths_by_tag[tag]
                need(source == root, "backbone")
                engine.restore(torch.load(path, map_location="cpu", weights_only=True))
            files[tag] = choose(shard, selected, cfg, ids, labels, model, tok, tag)
            print("CHOICES", tag, len(selected), files[tag], flush=True)
        prev.frozen.generate(
            folder,
            cfg,
            selected,
            [ids[c["id"]][1] for c in selected],
            model,
            tok,
            prev.infer.parse,
            BATCH,
            device.name,
        )
        files["program"] = digest(folder / "predictions/frozen.json")
        print("READY", sealed(folder / "ready.json", dict(protocol=cfg, files=files)))


def verify(shard, cs):
    folder = ROOT / str(shard)
    cfg = protocol(shard)
    h = load(folder / "ready.json")
    keys = {c["id"] for c in cs}
    need(h["protocol"] == cfg and len(keys) == N, "binding")
    out = {}
    for tag in TAGS:
        path = paths(shard, tag)
        v = load(path)
        need(
            digest(path) == h["files"][tag]
            and v["settings"] == cfg
            and v["tag"] == tag
            and v["hash"] == value_digest(v["choices"])
            and set(v["choices"]) == keys,
            "choice set",
        )
        out[tag] = v["choices"]
        for r in out[tag].values():
            validate_choice(r, r["prompt"])
    hashes, meta = prev.frozen.manifest(folder, cfg, cs)
    need(meta["predictions"] == h["files"]["program"], "program lock")
    records = {}
    for c in cs:
        k = c["id"]
        path = prev.frozen.prediction(folder, c)
        row = load(path)
        need(
            digest(path) == hashes[k] == value_digest(row)
            and row["case_id"] == k
            and row["settings"] == cfg,
            "program binding",
        )
        records[k] = row
    return dict(choices=out, programs=records)


def pack():
    with worker_lock(ROOT / "assembly.lock"):
        man, cs = inputs()
        payload = {}
        files = {}
        for j in (0, 1):
            payload[str(j)] = verify(j, [c for c in cs if c["shard"] == j])
            files[str(j)] = load(ROOT / str(j) / "ready.json")
            print("VERIFIED", j, len(payload[str(j)]["programs"]), flush=True)
        if not PAYLOAD.exists():
            tmp = PAYLOAD.with_suffix(".part")
            tmp.write_bytes(
                gzip.compress(
                    json.dumps(payload, ensure_ascii=False).encode("utf8"), mtime=0
                )
            )
            tmp.replace(PAYLOAD)
        need(
            json.loads(gzip.decompress(PAYLOAD.read_bytes())) == payload,
            "compressed archive",
        )
        sealed(
            PROVENANCE, dict(panel=digest(LOCK), runs=files, payload=digest(PAYLOAD))
        )
        for path in (LOCK, ROOT / "questions.json", PROVENANCE, PAYLOAD):
            print(path.name, path.stat().st_size, digest(path))


def status():
    for j in (0, 1):
        print(
            j,
            "compact",
            sum(paths(j, t).is_file() for t in TAGS),
            "full",
            len(list((ROOT / str(j) / "predictions").glob("p*.json"))),
            "sealed",
            (ROOT / str(j) / "ready.json").is_file(),
        )


if __name__ == "__main__":
    if sys.argv[1] == "status":
        status()
    elif sys.argv[1] == "pack":
        pack()
    else:
        run(int(sys.argv[1]), int(sys.argv[2]))
