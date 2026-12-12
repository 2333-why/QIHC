import random
import time
from pathlib import Path
import torch
from experiments.dcp_external_v2.gpu import Calls, draft
from experiments.dcp_transfer_v1.gpu import offload_long_activations
from experiments.pbit_joint_v1.modeling import token_weights
from experiments.pbit_joint_v1.run import optimize, training_status
from experiments.pbit_stack_v1.feedback import verify_patch
from experiments.pbit_stack_v1.gpu import restore
from experiments.posttraining_v1.engine import Engine
from experiments.posttraining_v1.data import target
from experiments.witness_verifier_v1.gpu import INSTRUCTION
from qihc.experiment_runtime.pbit_control import seed
from qihc.experiment_runtime.storage import digest, load, save
from qihc.modeling.active_protocol_v2 import model_prompt
from .common import ARMS, BASE, DS, FIT, MAN, once, pred, run
from .feedback import compile_only, reflect, double, proposal


def order(n, total, epochs, s, original):
    out = []
    for j in range(epochs):
        ids = list(range(n))
        random.Random(s + j).shuffle(ids)
        out.extend(ids)
    rest = list(range(n, total))
    random.Random(s).shuffle(rest)
    if original:
        rest = [out[j % len(out)] for j in range(len(rest))]
    return out + rest


def train(engine, m, ds, a):
    data = load(BASE / (ds + "_train.json"))
    name, _, suffix = a.partition("_")
    s = int(suffix or 17)
    torch.manual_seed(s)
    ref = torch.load(
        m["weights"]["judge_nlco" if ds == "nlco" else "sft"],
        map_location="cpu",
        weights_only=True,
    )
    engine.restore(ref)
    rows = data["examples"]
    steps = order(data["n"], len(rows), 2 if ds == "nlco" else 3, s, name == "original")
    dest = run("130") / "trained" / ds / a

    def backward(i):
        r = rows[i]
        y = target(r["gold"])
        ids = engine.encode(y) + [engine.tok.eos_token_id]
        cards = r["source"].get(name, r["cards"])
        w = (
            [1.0] * len(ids)
            if name == "equal"
            else token_weights(engine.tok, y, r["candidate"], r["gold"], cards) + [1.0]
        )
        with offload_long_activations(engine.net.config.hidden_size):
            loss = engine.backward(
                model_prompt(r["case"]),
                ids,
                "nll",
                weights=w,
                reference=None if name == "noKL" else ref,
            )
        return dict(
            loss=loss,
            case_id=r["case"]["id"],
            cards=len(cards),
            weighted_tokens=sum(x > 1 for x in w),
        )

    optimize(
        engine,
        dest,
        steps,
        2.5e-6 if ds == "nlco" else 5e-6,
        backward,
        dict(arm=a, dataset=ds, manifest=digest(MAN)),
    )
    status = training_status(dest, len(steps))
    if not status["passed"]:
        raise RuntimeError(status)
    save(dest / "complete.json", dict(status, sha=digest(dest / "adapter.pt")))


def train_shard(engine, m, i, k):
    for ds, a in [(d, a) for a in FIT for d in DS][i::k]:
        train(engine, m, ds, a)


def inference(n, engine, m, cases):
    initial = engine.snapshot()

    def use(a):
        if a == "base":
            engine.restore(initial)
        elif a.startswith("fit_"):
            dest = run("130") / "trained" / ds / a[4:]
            if load(dest / "complete.json")["sha"] != digest(dest / "adapter.pt"):
                raise ValueError(a)
            restore(engine, dest / "adapter.pt")
        else:
            restore(engine, m["weights"][a])
        engine.net.eval()

    arms = list(ARMS[n].values())
    for ds in DS:
        subset = [c for c in cases if c["dataset"] == ds]

        def apply(weight, arm, fn, kind="pred"):
            todo = [
                c
                for c in subset
                if not pred(arm, c, kind).exists() and not pred(arm, c).exists()
            ]
            if not todo:
                return
            use(weight)
            print(ds, kind, arm, len(todo), flush=True)
            for j, c in enumerate(todo):

                def compute():
                    ask = Calls(engine)
                    t = time.monotonic()
                    rec = fn(c, ask)
                    return dict(
                        rec, calls=ask.log, elapsed=time.monotonic() - t, adapter=weight
                    )

                once(pred(arm, c, kind), compute)
                if (j + 1) % 20 == 0:
                    print(arm, j + 1, len(todo), flush=True)

        for a in arms:
            if a in ("base", "sft", "solver_rl", "sdpo", "pvcd") or (
                a.startswith("fit_") and not a.endswith("_edit")
            ):
                apply(
                    a,
                    a,
                    lambda c, ask: draft(
                        c,
                        ask,
                        model_prompt(c) + INSTRUCTION,
                        seed(c["id"], "independent"),
                    ),
                )
        if "compile" in arms:
            apply(
                ds,
                "compile",
                lambda c, ask: compile_only(c, load(pred("fresh", c)), ask),
            )
            apply(ds, "self", lambda c, ask: reflect(c, load(pred("compile", c)), ask))
            apply(
                ds,
                "double",
                lambda c, ask: double(
                    c, load(pred("compile", c)), load(pred("self", c)), ask
                ),
            )
        edits = [
            a
            for a in arms
            if a.endswith(("_prompt", "_edit"))
            or a
            in (
                "legacy",
                "local",
                "uniform",
                "sa",
                "pt",
                "pbit",
                "shuffle",
                "assignment",
                "residual",
                "empty",
            )
        ]

        def original(a, c):
            src = a.rsplit("_", 1)[0] if a.endswith(("_prompt", "_edit")) else "fresh"
            return load(pred(src, c))

        for a in edits:
            w = (
                "base"
                if a.endswith("_prompt")
                else ("feedback" if a == "legacy" else "editor_" + ds)
            )

            def propose(c, ask, a=a):
                base = original(a, c)
                if base["model"] is None and a in (
                    "uniform",
                    "sa",
                    "pt",
                    "pbit",
                    "shuffle",
                    "assignment",
                    "residual",
                    "empty",
                ):
                    shared = pred("local", c, "proposal")
                    # A reused 1.25 endpoint may have no local proposal file.
                    if shared.exists():
                        return dict(load(shared), shared_compile=True)
                return proposal(c, base, a, ask)

            apply(w, a, propose, "proposal")
        for a in edits:
            w = "base" if a.endswith("_prompt") else "judge_" + ds

            def review(c, ask, a=a):
                p = load(pred(a, c, "proposal"))
                return dict(
                    verify_patch(c, original(a, c), p, ask),
                    proposal_calls=p["calls"],
                    proposal_seconds=p.get("elapsed"),
                )

            apply(w, a, review)
        for c in subset:
            for a in arms:
                if "model" not in load(pred(a, c)):
                    raise ValueError((a, c["id"]))


def worker(n, phase, i, k):
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 GPU required")
    props = torch.cuda.get_device_properties(0)
    if props.total_memory < 75 * 1024**3:
        raise RuntimeError("Insufficient VRAM")
    print(props, torch.__version__, torch.version.cuda, flush=True)
    torch.manual_seed(17)
    x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
    if (x @ x)[0, 0].item() != 64:
        raise RuntimeError("BF16 preflight")
    m = load(MAN)
    engine = Engine(Path(m["model"]))
    if phase == "train":
        train_shard(engine, m, i, k)
    else:
        inference(n, engine, m, load(BASE / "cases.json")[i::k])
    save(run(n) / "done" / f"{phase}-{i}-{k}.json", dict(manifest=digest(MAN)))
