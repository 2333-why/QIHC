"""Stratified 32B follow-up with the existing binary parser and search."""

import sys
from pathlib import Path
import hashlib
from collections import defaultdict

import numpy as np

from experiments.binary_language_v1 import frozen, notation
from experiments.blind_transfer_v1 import common as parent
from experiments.blind_transfer_v1.report import score_one, group
from experiments.blind_transfer_v1.replay import sealed
from experiments.direct_planning_v1 import run as plan
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from experiments.token_accounting_v1 import study as previous
from experiments.token_sensitivity_v1.study import savings, draws
from experiments.contract_feedback_v1.archive import require
from qihc.experiment_runtime.storage import digest, load, value_digest, worker_lock


OUT = previous.ROOT / "E005-1.121_binary32"
CHECK = OUT / "check.json"
PARTS = ("a", "b", "c")


def partition(cs):
    cells = defaultdict(list)
    for c in cs:
        cells[c["family"], len(c["variable_names"]), c["variant"]].append(c["id"])
    require(len(cells) == 36 and all(len(v) == 12 for v in cells.values()), "strata")
    labels = {}
    for ids in cells.values():
        for j, cid in enumerate(
            sorted(
                ids, key=lambda i: hashlib.sha256(("E005-1.121/" + i).encode()).digest()
            )
        ):
            labels[cid] = PARTS[j // 4]
    require(len(labels) == len(cs) == 432, "coverage")
    return {k: [c for c in cs if labels[c["id"]] == k] for k in PARTS}


def binding():
    return dict(
        code=digest(Path(__file__)),
        notation=digest(Path(notation.__file__)),
        frozen=digest(Path(frozen.__file__)),
        decoder=parent.code(["infer.py"]),
        model=plan.key(),
        old=previous.SOURCE["base"][1],
        batch=48,
        cap=4096,
    )


def encoded(tok, cs):
    return [notation.encode(tok, c) for c in cs]


def preflight():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(plan.check_model(), local_files_only=True)
    cases = plan.cases()
    old = previous.read("base")
    require(list(old) == [c["id"] for c in cases], "case order")
    tags = partition(cases)
    prompts = {}
    for tag, cs in tags.items():
        ids = encoded(tok, cs)
        prompts[tag] = value_digest(ids)
        print("PANEL", tag, len(cs), max(map(len, ids)), flush=True)
    check = dict(
        config=binding(),
        panels={k: [c["id"] for c in v] for k, v in tags.items()},
        tokens=prompts,
    )
    print("CHECK", sealed(CHECK, check), flush=True)


def inputs(tag):
    require(tag in PARTS, "unknown panel")
    check = load(CHECK)
    cs = partition(plan.cases())[tag]
    require(
        check["config"] == binding() and check["panels"][tag] == [c["id"] for c in cs],
        "panel binding",
    )
    return OUT / tag, cs, dict(lock=digest(CHECK), tag=tag)


def gpu(tag):
    import torch

    root, cs, cfg = inputs(tag)
    torch.set_num_threads(1)
    torch.manual_seed(17)
    card = torch.cuda.get_device_properties(0)
    require(
        "H200" in card.name
        and card.total_memory > 120 * 2**30
        and torch.cuda.is_bf16_supported(),
        "H200",
    )
    x = torch.ones(8, 8, dtype=torch.bfloat16, device="cuda")
    require(float((x @ x).mean()) == 8, "bf16")
    print("DEVICE", card.name, torch.__version__, flush=True)
    if (root / "predictions/frozen.json").is_file():
        frozen.manifest(root, cfg, cs)
        return
    net, tok, engine = plan.allocate(71, plan.check_model())
    net.gradient_checkpointing_disable()
    net.eval()
    ids = encoded(tok, cs)
    require(value_digest(ids) == load(CHECK)["tokens"][tag], "tokenization")
    frozen.generate(root, cfg, cs, ids, net, tok, notation.parse, 48, card.name)


def score(tag):
    root, cs, cfg = inputs(tag)
    frozen.replay(root, cfg, cs)
    with worker_lock(root / "report.lock"):
        hs, key = frozen.manifest(root, cfg, cs)
        f = root / "decisions/frozen.json"
        lock = load(f)
        require(lock["binding"] == key and set(lock["hashes"]) == set(hs), "lock")
        pairs = []
        for c in cs:
            cid = c["id"]
            p, d = frozen.prediction(root, c), frozen.decision(root, c)
            require(digest(p) == hs[cid] and digest(d) == lock["hashes"][cid], "sha")
            r, u = load(p), load(d)
            require(
                r["settings"] == cfg
                and u["binding"] == key
                and u["prediction"] == hs[cid],
                "prediction link",
            )
            pairs.append((c, r, u))
        reference = parent.OUT / "references.json"
        require(digest(reference) == load(parent.MAN)["references"], "references")
        oracle = load(reference)
        rows = [score_one(c, r, u, oracle[c["id"]]) for c, r, u in pairs]
        meta = dict(
            predictions=digest(root / "predictions/frozen.json"),
            decisions=digest(f),
            config=cfg,
            references=digest(reference),
            rows=rows,
            overview=group(rows),
        )
        print("SCORED", tag, sealed(root / "report.json", meta), flush=True)


def analyze(rows, old):
    require([v["id"] for v in rows] == [v["id"] for v in old], "order")
    require(len({v["id"] for v in rows}) == len(rows), "duplicate")
    tests = {}
    for arm in ("full", "highs"):
        diff = np.asarray([r["hits"][arm] for r in rows]) - np.asarray(
            [r["hits"][arm] for r in old]
        )
        z = paired(rows, diff.mean(1))
        z.update(wins=int((diff > 0).sum()), losses=int((diff < 0).sum()))
        tests[arm] = z
    holm(list(tests.values()))
    sample = draws(len(rows))
    cost = {
        k: savings(u, v, sample)
        for k, u, v in zip(
            ("input", "output", "total"),
            previous.cost(rows).T,
            previous.cost(old).T,
            strict=True,
        )
    }
    return dict(tests=tests, cost=cost)


def summarize(panel):
    require(panel in ("a", "all"), "report scope")
    sources = {}
    index = {}
    for tag in PARTS if panel == "all" else ("a",):
        root, cs, cfg = inputs(tag)
        f = root / "report.json"
        r = load(f)
        require(
            r["config"] == cfg
            and r["decisions"] == digest(root / "decisions/frozen.json")
            and r["predictions"] == digest(root / "predictions/frozen.json"),
            "report",
        )
        require([v["id"] for v in r["rows"]] == [c["id"] for c in cs], "records")
        sources[tag] = digest(f)
        index.update({q["id"]: q for q in r["rows"]})
    prior = previous.read("base")
    ids = [i for i in prior if i in index]
    require(len(ids) == len(index) == (432 if panel == "all" else 144), "coverage")
    rows, old = [index[i] for i in ids], [prior[i] for i in ids]
    data = dict(
        id="E005-1.121",
        panel=panel,
        lock=digest(CHECK),
        sources=sources,
        baseline=previous.SOURCE["base"][1],
        general=group(old),
        compact=group(rows),
        **analyze(rows, old),
    )
    print("SUMMARY", panel, sealed(OUT / (panel + ".json"), data), flush=True)


if __name__ == "__main__":
    {"gpu": gpu, "preflight": preflight, "score": score, "summarize": summarize}[
        sys.argv[1]
    ](*sys.argv[2:])
