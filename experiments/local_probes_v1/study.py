"""Independent jobs over one frozen, reference-free snapshot."""

import sys, time, subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from qihc.experiment_runtime.storage import load, save, digest, worker_lock
from experiments.feedback_routing_v1.study import cohort, old, PARENT, SEEDS
from experiments.intervention_replay_v1.shared import RESULTS, version
from . import control, feedback

OUT = RESULTS / "E005-1.40-41_local_probes"
PLAN = OUT / "manifest.json"


def code():
    return {
        p.name: digest(p)
        for p in Path(__file__).parent.glob("*.py")
        if not p.name.startswith("test")
    }


def build(row):
    c = row["case"]
    pilots = {}
    for s, ep in row["ends"].items():
        p = control.trial(row["a"], ep["prefix"], c["id"], int(s))
        if p is not None:
            if ep["prefix_evaluations"] != 1792 or ep["evaluations"] != 2048:
                raise ValueError("prefix")
            pilots[s] = p
    return dict(row, proposal=feedback.propose(row), pilots=pilots)


def verify():
    m = load(PLAN)
    if (
        m["code"] != code()
        or digest(OUT / "inputs.json") != m["inputs"]
        or digest(old.PLAN) != PARENT
    ):
        raise ValueError("snapshot changed")
    return m, load(OUT / "inputs.json")


def prepare():
    with worker_lock(OUT / "prepare.lock"):
        if PLAN.exists():
            print("READY", verify()[0]["counts"])
            return
        parent, rows = cohort()
        with ProcessPoolExecutor(max_workers=4) as pool:
            data = list(pool.map(build, rows))
        counts = {}
        for ds in ["nlco", "dcp"]:
            group = [r for r in data if r["case"]["dataset"] == ds]
            ps = [r["proposal"] for r in group if r["proposal"]]
            counts[ds] = dict(
                n=len(group),
                proposals=len(ps),
                adds=sum(p["add"] > 0 for p in ps),
                drops=sum(p["drop"] > 0 for p in ps),
                objectives=sum(p["objective"] for p in ps),
                pilots=sum(len(r["pilots"]) for r in group),
                different=sum(
                    len({str(c) for c in p["cards"]}) > 1
                    for r in group
                    for p in r["pilots"].values()
                ),
            )
        print("PREPARED", counts)
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(parent["model"], local_files_only=True)
        if not list(Path(parent["model"]).glob("*.safetensors")) or any(
            len(tok.encode(str(i), add_special_tokens=False)) != 1 for i in range(4)
        ):
            raise ValueError("model")
        save(OUT / "inputs.json", data)
        save(
            PLAN,
            dict(
                revision=version(),
                model=parent["model"],
                code=code(),
                counts=counts,
                inputs=digest(OUT / "inputs.json"),
                parent=PARENT,
                seeds=SEEDS,
            ),
        )
        print("READY", digest(PLAN))


def root(n):
    if n not in (40, 41):
        raise ValueError("experiment")
    return OUT / f"E005-1.{n}"


def path(n, folder, r):
    return root(n) / folder / (r["case"]["id"] + ".json")


def predict(n, r, rank):
    if n == 40:
        return feedback.decide(r["case"], r["proposal"], rank)
    return {
        s: control.choose(r["case"], r["a"], r["ends"][s]["prefix"], int(s), p, rank)
        for s, p in r["pilots"].items()
    }


def gpu(n):
    import torch
    from experiments.posttraining_v1.engine import Engine

    with worker_lock(root(n) / "gpu.lock"):
        m, rows = verify()
        h = digest(PLAN)
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("one BF16 GPU")
        prop = torch.cuda.get_device_properties(0)
        x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16)
        if prop.total_memory < 75 * 1024**3 or (x @ x)[0, 0].item() != 64:
            raise RuntimeError("GPU preflight")
        print(n, prop, torch.__version__, torch.version.cuda, m["revision"])
        torch.manual_seed(17)
        engine = Engine(Path(m["model"]))
        engine.net.eval()
        for i, r in enumerate(rows, 1):
            f = path(n, "predictions", r)
            if f.exists():
                if load(f)["manifest"] != h:
                    raise ValueError("prediction binding")
            else:
                t = time.monotonic()
                q = old.prior.Queries(engine)
                result = predict(n, r, q.rank)
                save(
                    f,
                    dict(
                        result=result,
                        manifest=h,
                        calls=q.log,
                        seconds=time.monotonic() - t,
                    ),
                )
            if i == 1 or i % 25 == 0:
                print("predicted", n, i)
            if i in (120, 420, 990):
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        __package__ + ".score",
                        str(n),
                        str(i),
                    ],
                    check=True,
                )
        print("COMPLETE", n, digest(root(n) / "report.json"))


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "gpu":
        gpu(int(sys.argv[2]))
    else:
        raise ValueError("action")
