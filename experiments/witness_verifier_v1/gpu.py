"""One fresh draft per case; the same queries are replayed under both verifier weights."""

from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from experiments.dcp_external_v2.gpu import Calls, draft
from experiments.dcp_transfer_v1.gpu import offload_long_activations, stop
from experiments.pbit_joint_v1.run import optimize, training_status
from experiments.pbit_stack_v1.gpu import restore
from experiments.posttraining_v1.engine import Engine
from qihc.experiment_runtime.pbit_control import seed
from qihc.experiment_runtime.storage import digest, load, save, worker_lock
from qihc.modeling.active_protocol_v2 import model_prompt
from .common import JUDGES, RUN, SOURCES, path, state
from .evidence import decision, prompt, questions, states

INSTRUCTION = (
    "\nReconstruct the model independently from the original text. "
    "Before returning the required JSON, check indices, units, inequality "
    "directions, quantifiers and the optimization direction. Output only the model."
)


def tokens(engine):
    ids = [engine.encode(x) for x in ("0", "1")]
    if any(len(v) != 1 for v in ids) or ids[0] == ids[1]:
        raise ValueError("Expected two distinct single-token labels")
    return [v[0] for v in ids]


def logits(engine, request, ids):
    # The first hidden vector predicts the first assistant token.
    h = engine.hidden(request, [ids[0]])[0]
    head = engine.net.lm_head
    bias = None if head.bias is None else head.bias[ids]
    return F.linear(h, head.weight[ids], bias).float()


@torch.no_grad()
def predict(engine, request, ids):
    size = len(engine.prefix(request))
    if size >= 8192:
        return None, size
    p = logits(engine, request, ids).softmax(-1)[1].item()
    if not 0 <= p <= 1:
        raise FloatingPointError("Nonfinite verifier output")
    return p, size


def train(engine, m):
    restore(engine, m["judge"])
    ids = tokens(engine)
    rows = load(RUN / "train.json")

    def backward(i):
        r = rows[i]
        with offload_long_activations(engine.net.config.hidden_size):
            loss = -logits(engine, r["prompt"], ids).log_softmax(-1)[r["label"]]
            loss.backward()
        return dict(case_id=r["id"], loss=loss.detach().item())

    optimize(
        engine,
        RUN / "trained",
        range(len(rows)),
        2.5e-6,
        backward,
        dict(manifest=digest(RUN / "manifest.json")),
    )
    for judge in JUDGES:
        restore(engine, m["judge"] if judge == "frozen" else RUN / "trained/adapter.pt")
        out = RUN / ("validation_" + judge + ".json")
        if not out.exists():
            results = []
            for r in load(RUN / "validation.json"):
                p, _ = predict(engine, r["prompt"], ids)
                results.append(
                    dict(
                        id=r["id"],
                        task=r["task"],
                        dataset=r["dataset"],
                        label=r["label"],
                        probability=p,
                    )
                )
            save(out, results)


def generate(engine, m, shard):
    for dataset in ("nlco", "dcp"):
        restore(engine, m["generator"][dataset])
        for c in load(RUN / "cases.json")[shard::4]:
            if c["dataset"] != dataset or path("candidate", c).exists():
                continue
            out = draft(
                c,
                Calls(engine),
                model_prompt(c) + INSTRUCTION,
                seed(c["id"], "independent"),
            )
            save(path("candidate", c), out)


def probes(c):
    out = path("probes", c)
    if out.exists():
        return load(out)
    left, right = load(path("incumbent", c)), load(path("candidate", c))["model"]
    record = {}
    reason = (
        "invalid_challenger"
        if right is None
        else (
            "invalid_incumbent"
            if left is None
            else "identical" if left == right else "probe"
        )
    )
    for kind in SOURCES:
        start = time.monotonic()
        items, attempts, n = [], 0, 0
        target = None
        if reason == "probe":
            pool, attempts, target = states((left, right), c["id"], kind)
            n = len(pool)
            items = questions((left, right), pool, c["id"])
        record[kind] = dict(
            reason=reason,
            queries=items,
            unique=n,
            attempts=attempts,
            clamp_variable=target,
            seconds=time.monotonic() - start,
        )
    save(out, record)
    return record


def classify(engine, m, shard):
    ids = tokens(engine)
    for judge in JUDGES:
        restore(engine, m["judge"] if judge == "frozen" else RUN / "trained/adapter.pt")
        for c in load(RUN / "cases.json")[shard::4]:
            out = path(judge, c)
            if out.exists():
                continue
            records = {}
            for source, probe in probes(c).items():
                start = time.monotonic()
                qs = probe["queries"]
                predictions = [
                    predict(engine, prompt(c, q["x"], q["y"]), ids) for q in qs
                ]
                ps = [p for p, _ in predictions]
                choice, votes = decision(ps, qs)
                if probe["reason"] == "invalid_incumbent":
                    choice = 1
                records[source] = dict(
                    choice=choice,
                    votes=votes,
                    probabilities=ps,
                    tokens=sum(n for p, n in predictions if p is not None),
                    calls=sum(p is not None for p in ps),
                    seconds=time.monotonic() - start,
                )
            save(out, records)


def worker(task, shard):
    if (
        torch.cuda.device_count() != 1
        or not torch.cuda.is_bf16_supported()
        or torch.cuda.get_device_properties(0).total_memory < 75 * 1024**3
    ):
        raise RuntimeError("Each worker requires one visible BF16 GPU with 75 GiB")
    m = state()
    torch.manual_seed(17)
    with worker_lock(RUN / "locks" / f"{task}_{shard}"):
        engine = Engine(Path(m["model"]))
        if task == "draft" and shard == 0:
            train(engine, m)
        if task == "draft":
            generate(engine, m, shard)
        else:
            classify(engine, m, shard)
        save(RUN / "done" / f"{task}_{shard}.json", True)


def launch():
    m = state(True, inference=True)
    devices = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if len(set(devices)) != 4 or len(devices) != 4 or torch.cuda.device_count() != 4:
        raise ValueError("Allocate four visible GPUs")

    def interrupt(*_):
        raise KeyboardInterrupt

    with worker_lock(RUN / "gpu.lock"), ExitStack() as jobs:
        jobs.callback(
            signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, interrupt)
        )
        (RUN / "logs").mkdir(exist_ok=True)
        for phase in ("draft", "judge"):
            live = []
            for i, device in enumerate(devices):
                if (RUN / "done" / f"{phase}_{i}.json").exists():
                    continue
                log = jobs.enter_context((RUN / "logs" / f"{phase}_{i}.log").open("ab"))
                p = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "experiments.witness_verifier_v1.run",
                        "worker",
                        phase,
                        str(i),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                )
                jobs.callback(stop, p)
                live.append((p, log))
            while live:
                for p, log in live.copy():
                    if p.poll() is None:
                        continue
                    if p.returncode:
                        raise RuntimeError(f"Worker exited {p.returncode}: {log.name}")
                    live.remove((p, log))
                if live:
                    time.sleep(1)
        if not training_status(RUN / "trained", m["counts"]["train"])["passed"]:
            raise RuntimeError("Incomplete verifier training")
