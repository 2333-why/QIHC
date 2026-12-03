"""Single-GPU post-training, position-swapped feedback inference, then paired evaluation."""

import argparse
import json
from pathlib import Path

from experiments.pbit_dual_v1.report import paired, summarize
from qihc.experiment_runtime.storage import digest, load, save, worker_lock
from .data import METHODS, RUN, STEPS, prepare, verify, vote


def gpu():
    import torch
    from experiments.witness_verifier_v1.gpu import (
        Engine,
        logits,
        tokens,
        predict,
        restore,
    )
    from experiments.dcp_transfer_v1.gpu import offload_long_activations
    from experiments.pbit_joint_v1.run import optimize

    with worker_lock(RUN / "gpu.lock"):
        m = verify(inference=True)
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Reserve one BF16 GPU")
        if digest(Path(m["adapter"])) != m["adapter_hash"]:
            raise ValueError("Changed initialization")
        torch.manual_seed(17)
        engine = Engine(Path(m["model"]))
        restore(engine, m["adapter"])
        ids = tokens(engine)
        train = load(RUN / "train.json")

        def backward(i):
            r = train[i]
            with offload_long_activations(engine.net.config.hidden_size):
                loss = -logits(engine, r["prompt"], ids).log_softmax(-1)[r["label"]]
                loss.backward()
            return dict(case_id=r["id"], loss=loss.detach().item())

        optimize(
            engine,
            RUN / "trained",
            list(range(STEPS)),
            1.25e-6,
            backward,
            dict(manifest=digest(RUN / "manifest.json")),
        )
        rows = list(load(RUN / "queries.json").values()) + load(RUN / "validation.json")
        prompts = sorted({r[k] for r in rows for k in ("xy", "yx") if r[k] is not None})
        for mode in ("trained", "frozen"):
            if mode == "frozen":
                restore(engine, m["adapter"])
            engine.net.eval()
            for i in range(0, len(prompts), 64):
                dest = RUN / "predictions" / mode / f"{i:06}.json"
                if not dest.exists():
                    save(
                        dest,
                        {p: predict(engine, p, ids)[0] for p in prompts[i : i + 64]},
                    )
            save(RUN / (mode + "_done.json"), dict(prompts=len(prompts)))
    report()


def report():
    if not all(
        (RUN / (mode + "_done.json")).exists() for mode in ("trained", "frozen")
    ):
        print("Pending GPU predictions")
        return
    m = verify()
    cases = load(RUN / "cases.json")
    queries = load(RUN / "queries.json")
    outcomes = load(RUN / "outcomes.json")
    val = load(RUN / "validation.json")
    probs = {}
    validation = {}
    for mode in ("trained", "frozen"):
        probs[mode] = {}
        for f in sorted((RUN / "predictions" / mode).glob("*.json")):
            probs[mode].update(load(f))
        v = probs[mode]
        correct = decisive = 0
        for r in val:
            a = vote(None, v[r["xy"]], v[r["yx"]])
            decisive += int(a is not None)
            correct += int(a == r["label"])
        validation[mode] = dict(pairs=len(val), decisive=decisive, correct=correct)
    groups = {}
    for name in ("nlco780", "dcp210", "dcp159"):
        subset = [
            c
            for c in cases
            if (
                c["dataset"] == "nlco"
                if name == "nlco780"
                else c["dataset"] == "dcp" and (name == "dcp210" or c["main"])
            )
        ]
        groups[name] = {}
        for method in METHODS:
            parts = []
            for c in subset:
                rs = {
                    p: {}
                    for p in (
                        "champion",
                        "fresh",
                        "default",
                        "frozen",
                        "trained",
                        "oracle",
                    )
                }
                for s in (17,) if c["dataset"] == "nlco" else (17, 29, 43):
                    key = json.dumps([c["dataset"], c["id"], method, s])
                    q, ends = queries[key], outcomes[key]
                    d = q["default"]
                    choices = dict(
                        champion=0,
                        fresh=1,
                        default=d,
                        oracle=max(
                            (d, 1 - d),
                            key=lambda j: (ends[j]["hit"], ends[j]["feasible"]),
                        ),
                    )
                    for mode in probs:
                        choices[mode] = (
                            d
                            if q["xy"] is None
                            else vote(d, probs[mode][q["xy"]], probs[mode][q["yx"]])
                        )
                    for p, j in choices.items():
                        rs[p][s] = dict(ends[j], switched=int(j != d))
                parts.append((c, rs))
            metrics = {}
            for p in parts[0][1]:
                series = [rs[p] for _, rs in parts]
                stat = summarize(series, len(series), len(series[0]))
                metrics[p] = {
                    k: stat[k]
                    for k in (
                        "hits",
                        "valid",
                        "feasible",
                        "mean_gap",
                        "gap_cases",
                        "mean_hit",
                        "repeats_completed",
                    )
                }
                metrics[p]["switches"] = sum(rs[17]["switched"] for rs in series)
                metrics[p]["unknown"] = sum(
                    bool(rs[17].get("unknown")) for rs in series
                )
            groups[name][method] = dict(
                arms=metrics,
                paired={
                    p: paired(parts, "trained", p)
                    for p in ("frozen", "default", "champion", "fresh")
                },
            )
    save(
        RUN / "report.json",
        dict(
            experiment="E005-1.26",
            complete=True,
            code=m["code"],
            counts=m["counts"],
            validation=validation,
            groups=groups,
        ),
    )
    print("COMPLETE", RUN / "report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "gpu", "report"))
    args = parser.parse_args()
    {"prepare": prepare, "gpu": gpu, "report": report}[args.action]()
