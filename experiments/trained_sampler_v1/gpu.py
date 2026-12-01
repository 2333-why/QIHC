"""Independent rank-16 LoRA runs from the same frozen Qwen3-32B checkpoint."""

import json
from pathlib import Path
import random

import torch
from experiments.witness_verifier_v1.gpu import Engine, logits, predict, restore, tokens
from experiments.pbit_joint_v1.run import optimize
from qihc.experiment_runtime.storage import digest, load, save, worker_lock
from .data import RUN, STEPS, source_hashes


def order(rows, role):
    pool = [
        [
            i
            for i, r in enumerate(rows)
            if r["label"] == label and (role == "pooled" or r["method"] == role)
        ]
        for label in (0, 1)
    ]
    rng = random.Random(17)
    indices = []
    for group in pool:
        if not group:
            raise ValueError("Empty label class")
        rng.shuffle(group)
        indices.extend(group[i % len(group)] for i in range(STEPS // 2))
    rng.shuffle(indices)
    return indices


def classify(engine, ids, role, name, prompts):
    out = RUN / "predictions" / role / name
    for i in range(0, len(prompts), 128):
        dest = out / f"{i:05}.json"
        if dest.exists():
            continue
        save(dest, {q: predict(engine, q, ids)[0] for q in prompts[i : i + 128]})


def worker(role):
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one BF16 GPU per worker")
    with worker_lock(RUN / f"{role}.lock"):
        m = load(RUN / "manifest.json")
        if m["source"] != source_hashes():
            raise ValueError("Worker code differs from preparation")
        for n in ("train.json", "validation.json", "queries.json"):
            if digest(RUN / n) != m["files"][n]:
                raise ValueError(f"Changed {n}")
        torch.manual_seed(17)
        engine = Engine(Path(m["model"]))
        restore(engine, m["adapter"])
        ids = tokens(engine)
        rows = load(RUN / "train.json")
        queries = load(RUN / "queries.json")
        validation = [
            r
            for r in load(RUN / "validation.json")
            if role == "pooled" or r["method"] == role
        ]
        prompts = sorted(
            {
                p
                for key, p in queries.items()
                if p is not None and (role == "pooled" or json.loads(key)[3] == role)
            }
            | {r["prompt"] for r in validation}
        )

        def backward(i):
            row = rows[i]
            loss = -logits(engine, row["prompt"], ids).log_softmax(-1)[row["label"]]
            loss.backward()
            return dict(
                case_id=row["id"],
                loss=loss.detach().item(),
                method=row["method"],
                label=row["label"],
            )

        optimize(
            engine,
            RUN / "trained" / role,
            order(rows, role),
            2.5e-6,
            backward,
            dict(manifest=digest(RUN / "manifest.json"), role=role),
        )
        engine.net.eval()
        classify(engine, ids, role, "trained", prompts)
        if role != "pooled":
            restore(engine, m["adapter"])
            engine.net.eval()
            classify(engine, ids, role, "frozen", prompts)
        save(
            RUN / f"done_{role}.json",
            dict(unique_prompts=len(prompts), training_steps=STEPS),
        )
