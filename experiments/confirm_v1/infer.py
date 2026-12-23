"""Offline inference. Decisions are committed before any reference is read."""

import sys, time
from pathlib import Path
from qihc.experiment_runtime.pbit_control import seed
from qihc.modeling.active_protocol_v2 import model_prompt
from experiments.paper_v1.common import lock
from experiments.paper_v1.feedback import compile_only
from experiments.sampler_transfer_v1.search import endpoints
from experiments.witness_lns_v1.methods import witness_pool
from experiments.witness_lns_v1.study import fingerprint
from experiments.feedback_routing_v1.policy import feedback
from experiments.structure_ablation_v1.study import Queries
from experiments.local_probes_v1 import control
from experiments.decision_audit_v1.policies import staged, agreement
from .common import (
    MAN,
    OUT,
    ROOT,
    run,
    inputs,
    load,
    save,
    digest,
    SEEDS,
    model_files,
    worker_lock,
)


def path(k, c):
    return OUT / "records" / k / (c["id"] + ".json")


def read(k, c, b):
    r = load(path(k, c))
    if r["manifest"] != b:
        raise ValueError(k)
    return r["value"]


def pair(c, a, b):
    r = dict(a=a, b=None, case=c, questions=[])
    if (
        a
        and b
        and fingerprint(a) != fingerprint(b)
        and [v["name"] for v in a["variables"]] == [v["name"] for v in b["variables"]]
    ):
        r.update(
            b=b,
            questions=witness_pool(a, b, c["id"], endpoints(a, "pbit", c["id"], 17)),
        )
    return r


def search(c, m, rank):
    out = []

    def ask(text, k):
        needle = "Pick one operator for six batches of 32 moves"
        if needle not in text:
            raise ValueError("control prompt")
        return rank(
            text.replace(
                needle,
                "Pick one operator for the first two batches of 32 moves. Four more batches of 32 will then use swap, local, swap, local (swap transfers one unit and local changes one or two units). Choose the first operator",
            ),
            k,
        )

    for s in SEEDS:
        if not m:
            out.append(None)
            continue
        ep = endpoints(m, "pbit", c["id"], s)
        p = control.trial(m, ep["prefix"], c["id"], s)
        if p is None:
            out.append(dict(fixed=ep["repaired"]))
            continue
        if (ep["prefix_evaluations"], ep["evaluations"]) != (1792, 2048):
            raise ValueError("budget")
        d = control.choose(c, m, ep["prefix"], s, p, ask)
        ends = staged(dict(case=c, a=m, pilots={str(s): p}), s, d)
        out.append(
            dict(
                fixed=ep["repaired"],
                cycle=control.finish(m, p, c["id"], s, "cycle"),
                **ends,
                decision=d,
                pilot=p,
            )
        )
    return out


def worker(n, i, k):
    import torch
    from experiments.posttraining_v1.engine import Engine
    from experiments.pbit_stack_v1.gpu import restore
    from experiments.witness_verifier_v1.gpu import INSTRUCTION
    from experiments.dcp_external_v2.gpu import Calls, draft

    m, rows = inputs(n)
    b = digest(MAN)
    rows = rows[i::k]
    if n == 47:
        rows = rows[::-1]
    if (
        not torch.cuda.is_bf16_supported()
        or torch.cuda.get_device_properties(0).total_memory < 75 * 2**30
    ):
        raise RuntimeError("BF16 or memory")
    torch.manual_seed(17)
    print("DEVICE", torch.cuda.get_device_name(), n, i, k, len(rows), b)
    if model_files(Path(m["model"])) != m["model_files"]:
        raise ValueError("model")
    for tag, f in m["weights"].items():
        if digest(Path(f)) != m["hashes"][tag]:
            raise ValueError(tag)

    def get(tag, c):
        return read(tag, c, b)

    def phase(tag, adapter, fn):
        todo = [c for c in rows if not path(tag, c).exists()]
        if todo:
            if adapter == "base":
                engine.restore(initial)
            elif adapter != "small":
                restore(engine, m["weights"][adapter])
            engine.net.eval()
            print("PHASE", tag, len(todo))
            for j, c in enumerate(todo, 1):
                dest = path(tag, c)
                with lock(dest.with_suffix(".lock")):
                    if not dest.exists():
                        t = time.monotonic()
                        with torch.inference_mode():
                            v = fn(c)
                        save(
                            dest,
                            dict(manifest=b, value=v, seconds=time.monotonic() - t),
                        )
                if j == 1 or j % 25 == 0:
                    print(tag, j, len(todo))
        for c in rows:
            get(tag, c)

    def generate(c):
        return draft(
            c,
            Calls(engine),
            model_prompt(c) + INSTRUCTION,
            seed(c["id"], "independent"),
        )

    def repair(c):
        a = Calls(engine)
        v = compile_only(c, get("fresh", c), a)
        return dict(model=v["model"], calls=a.log)

    def judge(c):
        r = pair(c, get("compile", c)["model"], get("equal", c)["model"])
        q = Queries(engine)
        return dict(
            **feedback(r, q.rank),
            available=r["b"] is not None,
            cards=len(r["questions"]),
            calls=q.log,
        )

    def route(c, combined=False):
        q = Queries(engine)
        a = get("compile", c)["model"]
        if (
            combined
            and agreement(get("frozen", c)["actions"], get("trained", c)["actions"])[
                "witness"
            ]
        ):
            a = get("equal", c)["model"]
        return dict(out=search(c, a, q.rank), calls=q.log)

    if n == 49:
        if model_files(ROOT) != load(OUT / "small.json")["files"]:
            raise ValueError("4B binding")
        engine = Engine(ROOT)
        phase("small", "small", generate)
        del engine
        import gc

        gc.collect()
        torch.cuda.empty_cache()
    engine = Engine(Path(m["model"]))
    initial = engine.snapshot()
    for a in {
        46: ["base", "sft", "equal", "fresh"],
        47: ["equal", "fresh"],
        48: ["fresh"],
        49: ["base", "fresh", "equal"],
    }[n]:
        phase(a, a, generate)
    if n != 46:
        phase("compile", "fresh", repair)
    if n in (47, 49):
        phase("frozen", "base", judge)
        phase("trained", "judge", judge)
    if n in (48, 49):
        phase("route", "base", route)
    if n == 49:
        phase("joint", "base", lambda c: route(c, True))
    save(run(n) / f"worker_{i}.json", dict(manifest=b, count=len(rows), shards=k))
    print("FROZEN", n, i)


if __name__ == "__main__":
    n, i, k = map(int, sys.argv[1:])
    with worker_lock(run(n) / f"worker_{i}.lock"):
        worker(n, i, k)
