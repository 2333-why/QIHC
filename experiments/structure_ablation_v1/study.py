"""E005-1.33 to 1.35. One input snapshot, deterministic order, resumable per case."""

from pathlib import Path
import time
import random
import os
import sys
import subprocess
import numpy as np
from qihc.experiment_runtime.storage import (
    digest,
    load,
    save,
    worker_lock,
    value_digest,
)
from experiments.intervention_replay_v1.shared import RESULTS, version
from experiments.paper_v1.common import BASE, MAN, pred, run
from experiments.sampler_transfer_v1.search import endpoints
from .methods import evidence, revise, choose

OUT = RESULTS / "E005-1.33-35_structure"
PLAN = OUT / "manifest.json"
SEEDS = (17, 29, 43)
WAVES = (120, 420, 990)
ARMS = ("text", "true", "shuffle")
PARENT = "321cffff5aa7afa59b5f220cd61afb58c2f79dea58cf7e64f655328df5cb6ac1"


def file(folder, c):
    return OUT / folder / (c["id"] + ".json")


def code():
    return {
        p.name: digest(p)
        for p in Path(__file__).parent.glob("*.py")
        if not p.name.startswith("test")
    }


def verify():
    m = load(PLAN)
    if (
        m["code"] != code()
        or digest(MAN) != PARENT
        or digest(OUT / "inputs.json") != m["inputs"]
    ):
        raise RuntimeError("Snapshot changed")
    return m, load(OUT / "inputs.json")


def prepare():
    from transformers import AutoTokenizer
    from experiments.intervention_replay_v1.control import SRC, fit
    from experiments.trained_sampler_v1.data import prompt
    from .methods import edit

    with worker_lock(OUT / "prep.lock"):
        if PLAN.exists():
            verify()
            print("PREPARED", digest(PLAN))
            return
        if digest(MAN) != PARENT:
            raise ValueError("historical manifest changed")
        m = load(MAN)
        if digest(BASE / "cases.json") != m["files"][str(BASE / "cases.json")]:
            raise ValueError("case list")
        tok = AutoTokenizer.from_pretrained(m["model"], local_files_only=True)
        if any(
            len(tok.encode(str(i), add_special_tokens=False)) != 1 for i in range(8)
        ):
            raise ValueError("digit ids")
        if not list(Path(m["model"]).glob("*.safetensors")):
            raise FileNotFoundError("weights")
        train = SRC / "train.json"
        if digest(train) != load(SRC / "manifest.json")["files"]["train.json"]:
            raise ValueError("ridge train")
        ridge = fit(load(train))
        cases = load(BASE / "cases.json")
        ds = [[c for c in cases if c["dataset"] == a] for a in ["nlco", "dcp"]]
        if list(map(len, ds)) != [780, 210] or len({c["id"] for c in cases}) != 990:
            raise ValueError("case count")
        for group in ds:
            random.Random(17).shuffle(group)
        # Spread templates and sizes without looking at any outcomes.
        order = sorted(
            [
                (i / len(group), j, c)
                for j, group in enumerate(ds)
                for i, c in enumerate(group)
            ]
        )
        rows = []
        seen = set()
        for i, (_, _, c) in enumerate(order):
            old = load(run("129") / "cases" / (c["id"] + ".json"))
            models = {}
            for k, a in [
                ("F01", "fresh"),
                ("F03", "compile"),
                ("F02", "self"),
                ("F04", "double"),
            ]:
                p = pred(a, c)
                if digest(p) != old[k]["sha"]:
                    raise ValueError(p)
                models[a] = load(p)["model"]
                if value_digest(models[a]) != old[k]["hash"]:
                    raise ValueError("model")
            valid = models.pop("fresh") is not None
            z = models["compile"]
            if z and c["dataset"] not in seen:
                ev = evidence(z, c["id"])
                assert edit(c, z, "{}") == z and ev["true"]
                start = endpoints(z, "pbit", c["id"], 17)["prefix"]
                print("check", c["dataset"], c["id"], ridge(prompt(z, "pbit", start)))
                seen.add(c["dataset"])
            rows.append(dict(case=c, models=models, valid=valid))
            if i % 100 == 99:
                print("verified", i + 1)
        save(OUT / "inputs.json", rows)
        save(
            PLAN,
            dict(
                revision=version(),
                code=code(),
                parent=PARENT,
                model=m["model"],
                inputs=digest(OUT / "inputs.json"),
                ridge=digest(train),
                dependencies=m["dependencies"],
                waves=WAVES,
                seeds=SEEDS,
            ),
        )
        print("READY", digest(PLAN), sum(r["valid"] for r in rows))


def infer(row, ask, rank):
    c = row["case"]
    target = file("predictions", c)
    if target.exists():
        return
    orig = row["models"]["compile"]
    out = dict(edits={}, branches={}, models={})
    if orig:
        tests = evidence(orig, c["id"])
        tests["text"] = []
        out["tests"] = tests
        for arm in ARMS:
            out["edits"][arm] = revise(c, orig, tests[arm], ask, rank)
        for a, m in [
            ("compile", orig),
            *((a, r["model"]) for a, r in out["edits"].items() if a != "shuffle"),
        ]:
            h = value_digest(m)
            out["models"][a] = h
            if h in out["branches"]:
                continue
            branch = out["branches"][h] = {}
            for s in SEEDS:
                ep = endpoints(m, "pbit", c["id"], s)
                plan = choose(c, m, ep["prefix"], rank, s)
                branch[str(s)] = dict(end=ep, plan=plan)
    return out


class Queries:
    def __init__(self, engine):
        self.engine = engine
        self.log = []
        self.ids = [engine.encode(str(i))[0] for i in range(8)]

    def ask(self, text):
        from experiments.feedback_active_v3.local_server import generate

        t = time.monotonic()
        size = len(self.engine.prefix(text))
        if size + 256 > 8192:
            self.log.append(dict(kind="edit", input=size, output=0, overflow=True))
            return ""
        r = generate(
            self.engine.local,
            dict(messages=[dict(content=text)], seed=17, max_tokens=256, temperature=0),
        )
        self.log.append(
            dict(
                kind="edit",
                input=size,
                output=r["usage"]["completion_tokens"],
                seconds=time.monotonic() - t,
            )
        )
        return r["choices"][0]["message"]["content"]

    def rank(self, text, k):
        from experiments.witness_verifier_v1.gpu import logits
        import torch

        t = time.monotonic()
        size = len(self.engine.prefix(text))
        if size >= 8192:
            self.log.append(dict(kind="rank", input=size, output=0, overflow=True))
            return None
        with torch.inference_mode():
            vals = logits(self.engine, text, self.ids[:k]).tolist()
        if not np.isfinite(vals).all():
            raise ValueError("nonfinite logits")
        self.log.append(
            dict(kind="rank", input=size, output=1, seconds=time.monotonic() - t)
        )
        return vals


def gpu():
    import torch
    from experiments.posttraining_v1.engine import Engine

    with worker_lock(OUT / "gpu.lock"):
        m, rows = verify()
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("need one BF16 GPU")
        props = torch.cuda.get_device_properties(0)
        x = torch.ones(64, 64, dtype=torch.bfloat16, device="cuda")
        if props.total_memory < 75 * 1024**3 or (x @ x)[0, 0].item() != 64:
            raise RuntimeError("GPU preflight")
        print(props, torch.__version__, torch.version.cuda, m["revision"])
        torch.manual_seed(17)
        engine = Engine(Path(m["model"]))
        engine.net.eval()
        for i, row in enumerate(rows, 1):
            path = file("predictions", row["case"])
            if not path.exists():
                q = Queries(engine)
                t = time.monotonic()
                result = infer(row, q.ask, q.rank)
                save(path, dict(result, calls=q.log, elapsed=time.monotonic() - t))
            if i == 1 or i % 10 == 0:
                print("predicted", i, flush=True)
            if i in WAVES:
                subprocess.run(
                    [sys.executable, "-u", "-m", __package__ + ".score", str(i)],
                    check=True,
                )
        print("COMPLETE", digest(OUT / "E005-1.35/report.json"))


if __name__ == "__main__":
    {"gpu": gpu, "prepare": prepare}[sys.argv[1]]()
