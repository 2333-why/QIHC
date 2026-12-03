from pathlib import Path
import torch

from experiments.dcp_external_v2.gpu import Calls, draft
from experiments.dcp_transfer_v1.gpu import offload_long_activations
from experiments.pbit_joint_v1.modeling import token_weights
from experiments.pbit_joint_v1.run import optimize
from experiments.pbit_stack_v1.feedback import verify_patch
from experiments.pbit_stack_v1.gpu import restore
from experiments.posttraining_v1.data import target
from experiments.posttraining_v1.engine import Engine
from qihc.experiment_runtime.pbit_control import seed
from qihc.experiment_runtime.storage import digest, load, save, worker_lock
from qihc.modeling.active_protocol_v2 import model_prompt
from .data import DATASETS, RUN, path, verify
from .method import propose


def train(engine, m, task):
    ds, role = task.split("_")
    rows = load(RUN / (task + ".json"))
    ref = torch.load(
        m["adapters"][ds if role == "model" else "feedback"],
        map_location="cpu",
        weights_only=True,
    )
    engine.restore(ref)

    def backward(i):
        r = rows[i]
        if role == "model":
            p, y = model_prompt(r["case"]), target(r["gold"])
            weights = token_weights(
                engine.tok, y, r["candidate"], r["gold"], r["cards"]
            ) + [1.0]
        else:
            p, y, weights = r["prompt"], r["target"], None
        ids = engine.encode(y) + [engine.tok.eos_token_id]
        with offload_long_activations(engine.net.config.hidden_size):
            loss = engine.backward(p, ids, "nll", weights=weights, reference=ref)
        return dict(
            case_id=r["case"]["id"],
            loss=loss,
            kind=r.get("kind", "model"),
            weighted_tokens=sum(w > 1 for w in weights or []),
        )

    optimize(
        engine,
        RUN / "trained" / task,
        list(range(len(rows))),
        1.25e-6,
        backward,
        dict(manifest=digest(RUN / "manifest.json"), task=task),
    )


def infer(engine, m, shard):
    anchors = load(RUN / "anchors.json")
    for ds in DATASETS:
        cases = [c for c in load(RUN / "cases.json")[shard::4] if c["dataset"] == ds]
        restore(engine, RUN / "trained" / (ds + "_model") / "adapter.pt")
        for c in cases:
            out = path("pred", c, "model")
            if not out.exists():
                save(
                    out,
                    draft(c, Calls(engine), model_prompt(c), seed(c["id"], "model")),
                )
        for phase in ("propose", "verify"):
            restore(
                engine,
                (
                    RUN / "trained" / (ds + "_editor") / "adapter.pt"
                    if phase == "propose"
                    else m["judges"][ds]
                ),
            )
            for c in cases:
                old = anchors[ds + "/" + c["id"]]
                for arm, base in (
                    ("feedback", old),
                    ("joint", load(path("pred", c, "model"))),
                ):
                    out = path("proposal" if phase == "propose" else "pred", c, arm)
                    if out.exists():
                        continue
                    sibling = path(
                        "proposal" if phase == "propose" else "pred", c, "feedback"
                    )
                    if (
                        arm == "joint"
                        and base["model"] == old["model"]
                        and (
                            base["model"] is not None
                            or base.get("error") == old.get("error")
                        )
                    ):
                        save(out, dict(load(sibling), reused=True))
                        continue
                    ask = Calls(engine)
                    r = (
                        propose(c, base, ask)
                        if phase == "propose"
                        else verify_patch(c, base, load(path("proposal", c, arm)), ask)
                    )
                    save(out, dict(r, calls=ask.log))


def worker(task):
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("One BF16 GPU per worker required")
    with worker_lock(RUN / "locks" / (task + ".lock")):
        m = verify()
        torch.manual_seed(17)
        engine = Engine(Path(m["model"]))
        if task.isdigit():
            infer(engine, m, int(task))
        else:
            train(engine, m, task)
        save(
            RUN / "done" / (task + ".json"),
            dict(task=task, manifest=digest(RUN / "manifest.json")),
        )
