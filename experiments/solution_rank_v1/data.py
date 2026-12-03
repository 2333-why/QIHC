"""Prepare paired solution judgments. Gold is used only for training labels and scoring."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random

from experiments.trained_sampler_v1.data import quality
from experiments.sampler_transfer_v1 import run as parent
from experiments.sampler_transfer_v1.search import METHODS, endpoints
from experiments.witness_verifier_v1.evidence import parent_id
from qihc.experiment_runtime.pbit_control import seed
from qihc.experiment_runtime.storage import digest, load, save, worker_lock

RUN = Path(
    os.getenv(
        "QIHC_SOLUTION_RANK_RUN",
        parent.external.BASE / "results/E005-1.26_solution_rank",
    )
)
STEPS = 320


def question(c, x, y):
    return (
        "Read ORIGINAL and the public variable order. Which submitted assignment is better? "
        "Prefer a feasible assignment. If both are feasible compare the original objective. "
        "Return 0 for the first, 1 for the second.\nORIGINAL:\n"
        + c["question"]
        + "\nOrder: "
        + json.dumps(c["variable_names"], ensure_ascii=False)
        + "\nFirst: "
        + json.dumps(x)
        + "\nSecond: "
        + json.dumps(y)
        + "\nChoice:"
    )


def vote(default, xy, yx):
    if xy is None or yx is None:
        return default
    if xy >= 0.6 and yx <= 0.4:
        return 1
    if xy <= 0.4 and yx >= 0.6:
        return 0
    return default


def training_pairs(item):
    ds, r = item
    c, gold, old = r["case"], r["gold"], r["candidate"]
    if old is not None and old["variables"] != gold["variables"]:
        old = None
    states = {}
    for m in METHODS:
        pool = []
        for model in [gold] if old is None or old == gold else [gold, old]:
            result = endpoints(model, m, c["id"], 31)
            pool.extend(result[k] for k in ("prefix", "raw", "repaired"))
        for x in pool:
            states.setdefault(tuple(x), m)
    pairs = []
    xs = list(states)
    values = [quality(gold, x) for x in xs]
    for i, x in enumerate(xs):
        for j in range(i):
            if values[i] != values[j]:
                pairs.append(
                    (
                        x,
                        xs[j],
                        int(values[j] > values[i]),
                        "feasibility" if values[i][0] != values[j][0] else "objective",
                    )
                )
    # A training-only counterexample can supply a missing feasibility/order comparison.
    for card in r["cards"]:
        x = tuple(card["x"])
        for y in [tuple(card["y"])] if "y" in card else xs[:3]:
            a, b = quality(gold, x), quality(gold, y)
            if a != b:
                pairs.append(
                    (x, y, int(b > a), "feasibility" if a[0] != b[0] else "objective")
                )
    random.Random(seed(c["id"], "pairs")).shuffle(pairs)
    seen = set()
    rows = []
    buckets = Counter()
    for x, y, label, kind in pairs:
        ident = tuple(sorted((x, y)))
        if ident in seen or buckets[kind] >= 4:
            continue
        seen.add(ident)
        buckets[kind] += 1
        rows.append(
            dict(
                id=c["id"],
                dataset=ds,
                kind=kind,
                xy=question(c, x, y),
                yx=question(c, y, x),
                label=label,
            )
        )
    return rows


def source():
    return {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(RUN / "prepare.lock"):
        if (RUN / "manifest.json").exists():
            verify()
            return
        t = parent.transfer
        old = load(parent.RUN / "manifest.json")
        cases = old["cases"]
        archive = (
            parent.external.ROOT
            / "docs/experiments/E005_posttraining/E005-1.23_report_20261202_001.json"
        )
        if digest(parent.RUN / "report.json") != digest(archive):
            raise ValueError("Unexpected parent scores")
        manifest = load(t.RUN / "manifest.json")
        corpus_file = t.RUN / "corpus.json"
        if digest(corpus_file) != manifest["files"][str(corpus_file)]:
            raise ValueError("Changed training corpus")
        corpus = load(corpus_file)
        ids = {c["id"] for c in cases}
        texts = {c["question"] for c in cases}
        templates = {c["template"] for c in cases if c["dataset"] == "dcp"}
        items = [(ds, r) for ds in ("nlco", "dcp") for r in corpus[ds]]
        for ds, r in items:
            c = r["case"]
            if (
                parent_id(c["id"]) in ids
                or c["question"] in texts
                or (ds == "dcp" and c["template"] in templates)
            ):
                raise ValueError("Train/test overlap")
        tok = AutoTokenizer.from_pretrained(manifest["model"], local_files_only=True)
        train, val = [], []
        with ProcessPoolExecutor(max_workers=4) as pool:
            for pairs in pool.map(training_pairs, items):
                for r in pairs:
                    if max(len(tok.encode(r[k])) for k in ("xy", "yx")) + 128 >= 8192:
                        continue
                    dest = (
                        val
                        if seed(r["dataset"], parent_id(r["id"]), "holdout") % 5 == 0
                        else train
                    )
                    dest.append(r)
        buckets = defaultdict(list)
        for r in train:
            buckets[r["dataset"], r["kind"]].append(r)
        if not val or not all(
            any(k[0] == ds for k in buckets) for ds in ("nlco", "dcp")
        ):
            raise ValueError("Missing training or validation strata")
        rng = random.Random(17)
        for v in buckets.values():
            rng.shuffle(v)
        keys = sorted(buckets)
        steps = []
        for i in range(STEPS // 2):
            k = keys[i % len(keys)]
            r = buckets[k][(i // len(keys)) % len(buckets[k])]
            steps.extend(
                [
                    dict(prompt=r["xy"], label=r["label"], id=r["id"]),
                    dict(prompt=r["yx"], label=1 - r["label"], id=r["id"]),
                ]
            )
        rng.shuffle(steps)
        files = {}

        def write(name, v):
            save(RUN / name, v)
            files[name] = digest(RUN / name)

        write("train.json", steps)
        write("validation.json", val)
        write("cases.json", cases)
        queries, answers = {}, {}
        for c in cases:
            scored = load(parent.file("scored", c))
            for k in METHODS:
                for s in parent.stack.seed_list(c, k):
                    key = json.dumps([c["dataset"], c["id"], k, s])
                    rows = [
                        scored["scores"][scored["models"][arm]][f"{k}/repaired/{s}"]
                        for arm in ("champion", "fresh")
                    ]
                    x, y = [r["x"] for r in rows]
                    default = int(c["dataset"] == "nlco")
                    if x is None and y is not None:
                        default = 1
                    if y is None and x is not None:
                        default = 0
                    distinct = x is not None and y is not None and x != y
                    queries[key] = dict(
                        default=default,
                        xy=question(c, x, y) if distinct else None,
                        yx=question(c, y, x) if distinct else None,
                    )
                    answers[key] = rows
        write("queries.json", queries)
        write("outcomes.json", answers)
        init = manifest["judges"]["nlco"]
        if digest(Path(init)) != manifest["files"][init]:
            raise ValueError("Changed adapter")
        save(
            RUN / "manifest.json",
            dict(
                code=parent.code(),
                source=source(),
                files=files,
                adapter=init,
                adapter_hash=digest(Path(init)),
                model=manifest["model"],
                counts=dict(
                    train_pairs=len(train),
                    validation_pairs=len(val),
                    steps=len(steps),
                    queries=len(queries),
                    distinct=sum(q["xy"] is not None for q in queries.values()),
                    strata={str(k): len(v) for k, v in buckets.items()},
                ),
            ),
        )
        print("READY", load(RUN / "manifest.json")["counts"], flush=True)


def verify(inference=False):
    m = load(RUN / "manifest.json")
    if m["source"] != source() or any(
        digest(RUN / n) != h
        for n, h in m["files"].items()
        if not (inference and n == "outcomes.json")
    ):
        raise ValueError("Preparation binding changed")
    return m
