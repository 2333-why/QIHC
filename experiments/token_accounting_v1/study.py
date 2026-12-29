"""Read-only token accounting over sealed outputs. No decoding or solver calls."""

import sys
from pathlib import Path

import numpy as np

from experiments.blind_transfer_v1.common import (
    BASE,
    digest,
    load,
    value_digest,
    require,
)
from experiments.blind_transfer_v1.replay import sealed

ROOT = BASE / "results"
OUT = ROOT / "E005-1.115_tokens"
PLAN = "E005-1.106_planning"
WRITER = "E005-1.71-76_blind/reports"
SOURCE = {
    "answer": (
        "E005-1.102_direct/base/report.json",
        "84669b3e334ff0882f7bbf69a8591db13cfc536c8f295d7de114a26054f02392",
    ),
    "two": (
        PLAN + "/rows.json",
        "fa08881fa38067d0db23d2a226115fb175e7d5e4f9c5cd697659aa70e9a51644",
    ),
    "base": (
        WRITER + "/base.json",
        "dcfe228795a9ae11427b5b65646e53a78748edc0c4cb91cd01dcca5666170104",
    ),
    "sft": (
        WRITER + "/sft.json",
        "eeb7451cd8b1557c194ff201704140bb69c39d289f3fa52aefb3af9112bb4dea",
    ),
    "fresh": (
        WRITER + "/fresh.json",
        "5f0f6dd5836c49c7e860921dcd89ffc6453402f5deb94ef8606df83ee1a60d78",
    ),
}
N = 432
SEED = 17
REPS = 5000


def publish(name, **fields):
    sha = sealed(OUT / (name + ".json"), dict(code=digest(Path(__file__)), **fields))
    print(name, sha, flush=True)


def index(items, n=N):
    items = [r for r in items if r["dataset"] == "novel"]
    ids = {r["id"]: r for r in items}
    require(len(items) == len(ids) == n, "question coverage")
    for r in items:
        require(
            type(r["prompt"]) is int
            and r["prompt"] > 0
            and type(r["tokens"]) is int
            and r["tokens"] >= 0,
            "token fields",
        )
    return ids


def read(key):
    file, sha = SOURCE[key]
    p = ROOT / file
    require(digest(p) == sha, "report changed: " + key)
    v = load(p)
    return index(v if key == "two" else v["rows"])


def aligned(a, b):
    require(
        a.keys() == b.keys() and all(a[k]["family"] == b[k]["family"] for k in a),
        "pairing",
    )


def cost(rows):
    x = np.asarray([[r["prompt"], r["tokens"]] for r in rows], dtype=np.int64)
    return np.column_stack((x, x.sum(axis=1)))


def savings(x, y, draw):
    """1 - ratio of paired totals. Do not average per-question percentages."""
    require(
        x.shape == y.shape and len(x) > 0 and np.all(x >= 0) and np.all(y >= 0), "costs"
    )
    require(y.sum() > 0, "empty denominator")
    den = y[draw].sum(axis=1)
    require(np.all(den > 0), "undefined bootstrap ratio")
    boot = 1 - x[draw].sum(axis=1) / den
    return dict(
        cost=int(x.sum()),
        baseline=int(y.sum()),
        ratio_saved=float(1 - x.sum() / y.sum()),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
        smaller=int((x < y).sum()),
        equal=int((x == y).sum()),
        larger=int((x > y).sum()),
    )


def compare_pair(program, baseline, ids):
    aligned(program, baseline)
    a, b = [[panel[i] for i in ids] for panel in (program, baseline)]
    x, y = cost(a), cost(b)
    n = len(ids)
    draw = np.random.default_rng(SEED).integers(0, n, (REPS, n))
    z = {
        name: savings(x[:, j], y[:, j], draw)
        for j, name in enumerate(("input", "output", "total"))
    }
    opt = np.asarray([r["hits"]["highs"][0] for r in a])
    ref = np.asarray([r["hit"] for r in b])
    wins = (opt == 1) & (ref == 0)
    cheaper = x[:, 2] < y[:, 2]
    return dict(
        n=n,
        **z,
        gains=int(wins.sum()),
        losses=int((opt < ref).sum()),
        cheaper_and_gain=int((cheaper & wins).sum()),
        cheaper_and_loss=int((cheaper & (opt < ref)).sum()),
        cheaper_and_tie=int((cheaper & (opt == ref)).sum()),
    )


def efficiency(tokens, hits, runs=1):
    return dict(
        hits=hits,
        runs_per_question=runs,
        tokens_per_hit=(tokens * runs / hits if hits else None),
    )


def summarize(name, rows):
    p, t, total = map(int, cost(rows).sum(axis=0))
    if name in ("answer", "two"):
        scores = dict(direct=efficiency(total, sum(r["hit"] for r in rows)))
    else:
        scores = {}
        for m in ("raw_local", "local", "raw", "full", "highs_raw", "highs"):
            repeat = 1 if m.startswith("highs") else 3
            require(all(len(r["hits"][m]) == repeat for r in rows), "seed panel")
            scores[m] = efficiency(total, sum(sum(r["hits"][m]) for r in rows), repeat)
    return dict(
        n=len(rows),
        calls=len(rows) * (2 if name == "two" else 1),
        input=p,
        output=t,
        total=total,
        scores=scores,
    )


def compare():
    groups = {k: read(k) for k in SOURCE}
    a = groups["base"]
    ids = list(a)
    for k in groups:
        aligned(a, groups[k])
    cases = {"all": ids, "valid_program": [i for i in ids if a[i]["valid"]]}
    for family in sorted({r["family"] for r in a.values()}):
        cases[family] = [i for i in ids if a[i]["family"] == family]
        require(len(cases[family]) == 72, "family count")
    pairs = {
        k: {g: compare_pair(a, groups[k], sample) for g, sample in cases.items()}
        for k in ("two", "answer")
    }
    counts = {k: summarize(k, [v[i] for i in ids]) for k, v in groups.items()}
    publish(
        "comparison",
        seed=SEED,
        reps=REPS,
        sources={k: v[1] for k, v in SOURCE.items()},
        counts=counts,
        pairs=pairs,
    )
    print("paired", pairs["two"]["all"]["total"])


def turns():
    from transformers import AutoTokenizer
    from experiments.direct_planning_v1 import run as plan

    cs = plan.cases()
    prior = read("two")
    tok = AutoTokenizer.from_pretrained(plan.check_model(), local_files_only=True)
    manifest = plan.OUT / "frozen.json"
    frozen = load(manifest)
    first = [plan.encode(tok, c) for c in cs]
    check = load(plan.CHECK)
    require(
        frozen["lock"] == digest(plan.CHECK)
        and check["key"] == plan.key()
        and check["prompts"] == value_digest(first)
        and check["second"] == value_digest([plan.encode(tok, c, "work") for c in cs]),
        "tokenizer settings",
    )
    require(set(frozen["hashes"]) == set(prior) == {c["id"] for c in cs}, "turns")
    data = []
    for c, initial in zip(cs, first, strict=True):
        i = c["id"]
        p = plan.path(c)
        require(digest(p) == frozen["hashes"][i], "prediction changed")
        z = load(p)
        require(z["case_id"] == i and z["lock"] == frozen["lock"], "binding")
        q = prior[i]
        n1, n2 = len(initial), len(plan.encode(tok, c, z["notes"]))
        require(n1 + n2 == z["prompt_tokens"] == q["prompt"], "inputs")
        require(
            q["plan"] == z["plan_tokens"]
            and q["final"] == z["final_tokens"]
            and q["plan"] + q["final"] == q["tokens"] == z["completion_tokens"],
            "outputs",
        )
        data.append(
            dict(id=i, input1=n1, input2=n2, output1=q["plan"], output2=q["final"])
        )
    counts = {
        k: sum(r[k] for r in data) for k in ("input1", "output1", "input2", "output2")
    }
    raw = sealed(OUT / "turns-rows.json", data)
    publish("turns", source=digest(manifest), rows=raw, n=len(data), counts=counts)
    print(counts)


def train_counts(items, order, observations):
    results = dict(steps=len(order), input=0, targets=0, weighted=0)
    for j, r in zip(order, observations, strict=True):
        example = items[j]
        require(
            r["case_id"] == example["id"] and r["tokens"] == len(example["ids"]) + 1,
            "supervised sequence including EOS",
        )
        require(
            example["prefix"] > 0 and 0 <= r["weighted_tokens"] < r["tokens"], "tokens"
        )
        results["input"] += example["prefix"]
        results["targets"] += r["tokens"]
        results["weighted"] += r["weighted_tokens"]
    results["total"] = results["input"] + results["targets"]
    return results


def training():
    from experiments.blind_training_v1 import data as small
    from experiments.llama_training_v1 import data as llama

    estimates = {}
    for data in (small, llama):
        m = load(data.LOCK)
        require(digest(data.DATA) == m["data"], "supervision")
        items = load(data.DATA)
        seeds = [17] if data == llama else [17, 29, 43]
        names = (
            ("sft", "bridge", "guided", "equal") if data == llama else tuple(small.LR)
        )
        for seed in seeds:
            for arm in names:
                path = data.trained(arm) if data == llama else data.trained(seed, arm)
                manifest = path / "complete.json"
                meta = load(manifest)
                b = meta["binding"]
                order = small.schedule(arm, seed)
                require(
                    b["data"] == digest(data.LOCK)
                    and b["arm"] == arm
                    and b["seed"] == seed
                    and b["order"] == value_digest(order),
                    "training",
                )
                steps = sorted((path / "steps").glob("*.json"))
                require(
                    [p.name for p in steps]
                    == [f"{j:05d}.json" for j in range(len(order))],
                    "training step sequence",
                )
                v = train_counts(items, order, (load(p) for p in steps))
                st = meta["status"]
                require(
                    st["passed"]
                    and st["steps"] == st["expected_steps"] == v["steps"]
                    and st["weighted_tokens"] == v["weighted"],
                    "incomplete training",
                )
                model = "llama" if data == llama else "qwen4"
                estimates[f"{model}.{seed}.{arm}"] = dict(**v, source=digest(manifest))
    publish("training", stages=estimates)
    print("training stages", len(estimates))


def structural(tag):
    from experiments.structural_policy_v1 import infer, cohort
    from experiments.binary_language_v1 import frozen

    require(tag in ("q32", "q4"), "tag")
    cs = cohort.panel()
    p = cohort.OUT / tag
    hs, _ = frozen.manifest(p, infer.config(tag), cs)
    rows = []
    for c in cs:
        i = c["id"]
        file = frozen.prediction(p, c)
        require(digest(file) == hs[i], "prediction file")
        z = load(file)
        require(
            z["case_id"] == i
            and z["prompt_tokens"] > 0
            and z["completion_tokens"] >= 0,
            "tokens",
        )
        rows.append(
            dict(
                id=i,
                family=c["family"],
                prompt=z["prompt_tokens"],
                tokens=z["completion_tokens"],
            )
        )
    raw = sealed(OUT / (tag + "-rows.json"), rows)
    publish(
        tag,
        source=digest(p / "predictions/frozen.json"),
        rows=raw,
        n=len(cs),
        prompt=sum(r["prompt"] for r in rows),
        tokens=sum(r["tokens"] for r in rows),
    )


if __name__ == "__main__":
    op, *args = sys.argv[1:]
    {
        "compare": compare,
        "turns": turns,
        "training": training,
        "structural": structural,
    }[op](*args)
