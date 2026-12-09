"""Matched-pair solution preference training on the locked E005-1.26 candidates."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

from experiments.solution_rank_v1 import data as prior
from experiments.pbit_dual_v1.report import paired, summarize
from qihc.experiment_runtime.storage import digest, load, save, worker_lock

RUN = prior.RUN.parent / "E005-1.27_paired_margin"
LIMIT = math.log(1.5)
BASE_REPORT = "92bd7885a916d5b02c8b3da598357d60d5a1be3eded1439b99acf07f2afc1c3a"


def reverse_prompt(prompt):
    stem, tail = prompt.rsplit("\nFirst: ", 1)
    xy, suffix = tail.rsplit("\nChoice:", 1)
    first, second = xy.split("\nSecond: ")
    return f"{stem}\nFirst: {second}\nSecond: {first}\nChoice:{suffix}"


def match_pairs(rows):
    counts = Counter((r["id"], r["prompt"], r["label"]) for r in rows)
    pairs = []
    for (cid, xy, label), n in sorted(counts.items()):
        yx = reverse_prompt(xy)
        if counts[cid, yx, 1-label] != n:
            raise ValueError("Unmatched reversed training prompt")
        if xy < yx:
            pairs.extend([dict(id=cid, xy=xy, yx=yx, label=label)] * n)
    if len(pairs) * 2 != len(rows) or len(pairs) != 160:
        raise ValueError("Unexpected paired training budget")
    random.Random(17).shuffle(pairs)
    return pairs


def prepare():
    with worker_lock(RUN / "prepare.lock"):
        m = prior.verify()
        if digest(prior.RUN / "report.json") != BASE_REPORT:
            raise ValueError("Unexpected E005-1.26 report")
        pairs = match_pairs(load(prior.RUN / "train.json"))
        files = sorted((prior.RUN / "predictions/trained").glob("*.json"))
        if not files or not (prior.RUN / "trained_done.json").is_file():
            raise ValueError("Missing trained control predictions")
        binding = dict(code=prior.parent.code(), parent=digest(prior.RUN/"manifest.json"),
                       source=digest(Path(__file__)), adapter=m["adapter_hash"],
                       control={p.name: digest(p) for p in files})
        path = RUN / "manifest.json"
        if path.exists():
            if load(path) != binding or load(RUN/"pairs.json") != pairs:
                raise ValueError("Preparation changed: use the pinned run revision")
        else:
            save(RUN/"pairs.json", pairs)
            save(path, binding)
        print("READY", len(pairs), m["counts"]["queries"], flush=True)


def verify():
    b = load(RUN/"manifest.json")
    if (digest(Path(__file__)) != b["source"] or
        digest(prior.RUN/"manifest.json") != b["parent"]):
        raise ValueError("Run or parent changed")
    return b


def centered(default, xy, yx):
    if xy is None or yx is None:
        return default
    def logodds(p):
        p = max(1e-7, min(1-1e-7, p))
        return math.log(p) - math.log1p(-p)
    margin = (logodds(xy) - logodds(yx)) / 2
    return int(margin > 0) if abs(margin) >= LIMIT else default


def gpu():
    import torch
    from experiments.witness_verifier_v1.gpu import Engine, logits, tokens, restore, predict
    from experiments.dcp_transfer_v1.gpu import offload_long_activations
    from experiments.pbit_joint_v1.run import optimize

    with worker_lock(RUN/"gpu.lock"):
        b = verify()
        m = prior.verify(inference=True)
        pairs = match_pairs(load(prior.RUN/"train.json"))
        if pairs != load(RUN/"pairs.json") or digest(Path(m["adapter"])) != b["adapter"]:
            raise ValueError("Training inputs changed")
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("One BF16 GPU required")
        torch.manual_seed(17)
        engine = Engine(Path(m["model"]))
        restore(engine, m["adapter"])
        ids = tokens(engine)

        def backward(i):
            r = pairs[i]
            with offload_long_activations(engine.net.config.hidden_size):
                a = logits(engine, r["xy"], ids).diff().squeeze()
                b = logits(engine, r["yx"], ids).diff().squeeze()
                sign = 2*r["label"]-1
                loss = torch.nn.functional.softplus(-sign*(a-b)/2)
                loss.backward()
            return dict(case_id=r["id"], loss=loss.detach().item())

        optimize(engine, RUN/"trained", list(range(len(pairs))), 1.25e-6,
                 backward, dict(manifest=digest(RUN/"manifest.json")))
        engine.net.eval()
        rows = list(load(prior.RUN/"queries.json").values()) + load(prior.RUN/"validation.json")
        prompts = sorted({r[k] for r in rows for k in ("xy","yx") if r[k] is not None})
        for i in range(0,len(prompts),64):
            chunk = prompts[i:i+64]
            path = RUN/"predictions"/f"{i:06}.json"
            if not path.exists():
                save(path,{p:predict(engine,p,ids)[0] for p in chunk})
        save(RUN/"done.json",dict(prompts=len(prompts)))
    report()


def predictions(folder):
    out = {}
    for path in sorted(folder.glob("*.json")):
        out.update(load(path))
    return out


def report():
    b = verify()
    prior.verify()
    if not (RUN/"done.json").is_file():
        print("Pending paired-model predictions")
        return
    folder = prior.RUN/"predictions/trained"
    if {p.name:digest(p) for p in folder.glob("*.json")} != b["control"]:
        raise ValueError("Control predictions changed")
    old, new = predictions(folder), predictions(RUN/"predictions")
    arms = {"previous":(old,prior.vote), "previous_centered":(old,centered),
            "paired_vote":(new,prior.vote), "paired_centered":(new,centered)}
    def choices(row, default):
        return {k: (fn(default, probs[row["xy"]], probs[row["yx"]])
                    if row["xy"] is not None else default)
                for k,(probs,fn) in arms.items()}
    validation = load(prior.RUN/"validation.json")
    val = {arm:dict(decisive=0,correct=0,total=len(validation)) for arm in arms}
    for row in validation:
        for arm,pick in choices(row,None).items():
            val[arm]["decisive"] += int(pick is not None)
            val[arm]["correct"] += int(pick == row["label"])
    queries, ends = (load(prior.RUN/name) for name in ("queries.json","outcomes.json"))
    cases = load(prior.RUN/"cases.json")
    groups = {}
    for name in ("nlco780","dcp210","dcp159"):
        subset = [c for c in cases if (c["dataset"]=="nlco" if name=="nlco780"
                  else c["dataset"]=="dcp" and (name=="dcp210" or c["main"]))]
        groups[name] = {}
        for method in prior.METHODS:
            parts = []
            for c in subset:
                rows = {a:{} for a in ["default",*arms]}
                for seed in ((17,) if c["dataset"]=="nlco" else (17,29,43)):
                    key = json.dumps([c["dataset"],c["id"],method,seed])
                    q = queries[key]
                    d = q["default"]
                    for a,pick in dict(default=d,**choices(q,d)).items():
                        rows[a][seed] = dict(ends[key][pick],switched=int(pick!=d))
                parts.append((c,rows))
            metrics = {}
            for a in parts[0][1]:
                series = [rows[a] for _,rows in parts]
                stat = summarize(series,len(series),len(series[0]))
                metrics[a] = {k:stat[k] for k in ("hits","feasible","valid","mean_hit","mean_gap","gap_cases","repeats_completed")}
                metrics[a]["switches"] = sum(r[17]["switched"] for r in series)
            groups[name][method] = dict(arms=metrics,paired={
                a:paired(parts,"paired_centered",a) for a in metrics if a!="paired_centered"})
    save(RUN/"report.json",dict(experiment="E005-1.27",complete=True,code=b["code"],
                                cases=len(cases),queries=len(queries),validation=val,groups=groups))
    print("COMPLETE",RUN/"report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","gpu","report"))
    {"prepare":prepare,"gpu":gpu,"report":report}[parser.parse_args().action]()
