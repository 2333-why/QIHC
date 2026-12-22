"""Prepare disjoint preference training and screen the policy menu before LLM routing."""

import os, sys, random, time, subprocess
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from qihc.experiment_runtime.storage import load, save, worker_lock, digest
from experiments.intervention_replay_v1.shared import RESULTS, version
from experiments.witness_lns_v1 import study as old
from experiments.witness_verifier_v1.evidence import parent_id
from experiments.sampler_transfer_v1.search import endpoints
from .policy import MENU, portfolio, train_pair, key, seed, choose, feedback

OUT = RESULTS / "E005-1.38-39_feedback_routing"
PLAN = OUT / "manifest.json"
CORPUS = RESULTS / "E005-1.20_dcp_transfer/corpus.json"
PARENT = "eecfabe85fe3246879e9362062b0c3f5743c8af10938eac5e9d8b302ddaae092"
DATA = "c4578775b4809e40b9958a9821dc121fdfbe35639b710540afb32bf9fdf7e715"
SEEDS = old.SEEDS


def code():
    return {
        p.name: digest(p)
        for p in Path(__file__).parent.glob("*.py")
        if not p.name.startswith("test")
    }


def cohort():
    if digest(old.PLAN) != PARENT:
        raise ValueError("changed parent")
    m, rows = old.verify()
    if len(rows) != 990 or len({r["case"]["id"] for r in rows}) != 990:
        raise ValueError("cohort")
    return m, rows


def split(data, rows):
    cases = [r["case"] for r in rows]
    ids = {parent_id(c["id"]) for c in cases}
    texts = {" ".join(c["question"].split()).casefold() for c in cases}
    templates = {c["template"] for c in cases if c["dataset"] == "dcp"}
    train, dev = [], []
    for ds in ("nlco", "dcp"):
        for r in data[ds]:
            c = r["case"]
            pid = parent_id(c["id"])
            if (
                pid in ids
                or " ".join(c["question"].split()).casefold() in texts
                or (ds == "dcp" and c["template"] in templates)
            ):
                raise ValueError("overlap " + c["id"])
            if ds == "nlco" and seed(pid, "dev139") % 3 == 0:
                dev.append(r)
            else:
                train.append(r)
    return train, dev


def dev_score(r):
    m = r["gold"]
    cid = r["case"]["id"]
    result = []
    for s in SEEDS:
        ep = endpoints(m, "pbit", cid, s)
        scores = {k: key(m, x) for k, x in portfolio(m, ep, cid, s).items()}
        best = min(scores.values())
        result.append(
            dict(
                id=cid,
                seed=s,
                values=scores,
                top=[k for k, v in scores.items() if v == best and not v[0]],
            )
        )
    return result


def screen(dev):
    n = len(dev)
    if not n:
        raise ValueError("empty development split")
    counts = {k: sum(k in r["top"] for r in dev) for k in MENU}
    union = sum(bool(r["top"]) for r in dev)
    delta = union - max(counts.values())
    return dict(
        n=n,
        counts=counts,
        union=union,
        gap=delta,
        passed=delta >= 3 and delta * 100 >= n,
    )


def verify():
    m = load(PLAN)
    if m["code"] != code() or any(digest(OUT / f) != v for f, v in m["files"].items()):
        raise ValueError("changed files")
    return m, cohort()[1]


def prepare():
    with worker_lock(OUT / "prepare.lock"):
        if PLAN.exists():
            print("READY", verify()[0]["screen"])
            return
        m, rows = cohort()
        if digest(CORPUS) != DATA:
            raise ValueError("changed training corpus")
        train, dev = split(load(CORPUS), rows)
        print("split", len(train), len(dev))
        with ProcessPoolExecutor(max_workers=4) as pool:
            results = [x for batch in pool.map(dev_score, dev) for x in batch]
            pairs = [p for p in pool.map(train_pair, train) if p]
        gate = screen(results)
        print("DEV", gate, "pairs", len(pairs))
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(m["model"], local_files_only=True)
        if not list(Path(m["model"]).glob("*.safetensors")) or any(
            len(tok.encode(str(i), add_special_tokens=False)) != 1 for i in range(5)
        ):
            raise ValueError("model")
        pairs = [
            p
            for p in pairs
            if max(len(tok.encode(t)) for t in p["prompts"]) + 128 <= 3072
        ]
        random.Random(17).shuffle(pairs)
        if not pairs:
            raise ValueError("no train pairs")
        save(OUT / "train.json", pairs[:160])
        save(OUT / "dev.json", results)
        save(
            PLAN,
            dict(
                revision=version(),
                model=m["model"],
                code=code(),
                parent=PARENT,
                corpus=DATA,
                screen=gate,
                train_cases=len(train),
                dev_cases=len(dev),
                pairs=min(160, len(pairs)),
                files={f: digest(OUT / f) for f in ["train.json", "dev.json"]},
            ),
        )
        print("READY", len(pairs[:160]), digest(PLAN), gate)


def path(which, r):
    return OUT / which / (r["case"]["id"] + ".json")


def route(r, rank):
    return {
        s: choose(r["case"], r["a"], ep["prefix"], int(s), rank)
        for s, ep in r["ends"].items()
    }


def infer(engine, rows, tag):
    engine.net.eval()
    binding = digest(PLAN)
    for i, r in enumerate(rows, 1):
        f = path(tag, r)
        if not f.exists():
            q = old.prior.Queries(engine)
            start = time.monotonic()
            result = (route if tag == "route" else feedback)(r, q.rank)
            save(
                f,
                dict(
                    result=result,
                    calls=q.log,
                    seconds=time.monotonic() - start,
                    manifest=binding,
                ),
            )
        elif load(f)["manifest"] != binding:
            raise ValueError("wrong prediction")
        if i == 1 or i % 50 == 0:
            print(tag, i)


def train(engine):
    import torch
    from experiments.witness_verifier_v1.gpu import logits, tokens
    from experiments.dcp_transfer_v1.gpu import offload_long_activations
    from experiments.pbit_joint_v1.run import optimize, training_status

    ids = tokens(engine)
    pairs = load(OUT / "train.json")

    def backward(i):
        p = pairs[i]
        total = 0.0
        for t, k in zip(p["prompts"], p["labels"], strict=True):
            if len(engine.prefix(t)) >= 3072:
                raise ValueError("training overflow")
            with offload_long_activations(engine.net.config.hidden_size):
                loss = -logits(engine, t, ids).log_softmax(-1)[k] * 0.5
                loss.backward()
                total += loss.detach().item()
        return dict(case_id=p["id"], loss=total, weighted_tokens=2)

    dest = OUT / "trained"
    optimize(
        engine,
        dest,
        list(range(len(pairs))),
        1.25e-6,
        backward,
        dict(manifest=digest(PLAN)),
    )
    status = training_status(dest, len(pairs))
    if not status["passed"]:
        raise RuntimeError("training incomplete")
    save(OUT / "training.json", dict(status, sha=digest(dest / "adapter.pt")))
    print("TRAINED", status)


def gpu():
    import torch
    from experiments.posttraining_v1.engine import Engine

    with worker_lock(OUT / "gpu.lock"):
        m, rows = verify()
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("one BF16 GPU required")
        prop = torch.cuda.get_device_properties(0)
        x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
        if prop.total_memory < 75 * 1024**3 or (x @ x)[0, 0].item() != 64:
            raise RuntimeError("GPU preflight")
        print(prop, torch.__version__, torch.version.cuda, m["revision"])
        torch.manual_seed(17)
        engine = Engine(Path(m["model"]))
        if m["screen"]["passed"]:
            infer(engine, rows, "route")
        else:
            print("139 CPU portfolio only", m["screen"])
        torch.cuda.empty_cache()
        train(engine)
        infer(engine, rows, "feedback")
        subprocess.run([sys.executable, "-u", "-m", __package__ + ".score"], check=True)
        print("COMPLETE", *[digest(OUT / f"E005-1.{n}/report.json") for n in (38, 39)])


if __name__ == "__main__":
    {"prepare": prepare, "gpu": gpu}[sys.argv[1]]()
