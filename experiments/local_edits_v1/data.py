import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.dcp_transfer_v1 import common as transfer
from experiments.pvcd_cycle_v1.evidence import cards_from_states
from experiments.posttraining_v1.data import target
from experiments.sampler_transfer_v1 import run as parent
from experiments.witness_verifier_v1.evidence import parent_id
from qihc.experiment_runtime.pbit_control import seed
from qihc.experiment_runtime.storage import digest, load, save, worker_lock
from qihc.modeling.active_protocol_v2 import model_prompt
from .method import probe, edit_prompt, target_edit, decode

RUN = Path(
    os.getenv(
        "QIHC_LOCAL_EDITS_RUN", parent.external.BASE / "results/E005-1.25_local_edits"
    )
)
DATASETS = ("nlco", "dcp")
NEW = ("model", "feedback", "joint")
STEPS = 160


def path(kind, c, arm):
    return RUN / kind / arm / c["dataset"] / (c["id"] + ".json")


def sources():
    return {p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}


def prep_row(item):
    ds, r, i = item

    def ordered(model):
        # The production parser orders additive quadratic terms by variable pair.
        if model is None:
            return None
        obj = model["objective"]
        return dict(model, objective=dict(obj, quadratic=sorted(obj["quadratic"])))

    c, m, g = r["case"], ordered(r["candidate"]), ordered(r["gold"])
    compatible = m is not None and m["variables"] == g["variables"]
    pairs = probe(m, c["id"]) if compatible else []
    xs = [x for pair in pairs for x in pair]
    cards = cards_from_states(m, g, xs) if xs else []
    cards = list({str(card): card for card in [*r["cards"], *cards]}.values())
    model = dict(r, candidate=m, gold=g, cards=cards)
    kind = None
    if m is None or i % 6 == 0:
        kind = "compile"
        old = None
        ask = edit_prompt(c, None, [])
        answer = target(g)
    elif i % 6 == 1 or m == g:
        kind = "keep"
        old = g
        ask = edit_prompt(c, g, probe(g, c["id"]))
        answer = target_edit(g, g)
    elif compatible and cards:
        kind = "edit"
        old = m
        ask = edit_prompt(c, m, pairs)
        answer = target_edit(m, g)
    if kind is None:
        return ds, model, None
    if decode(answer, c, old) != g:
        raise ValueError("Supervision failed round trip: " + c["id"])
    return ds, model, dict(case=c, prompt=ask, target=answer, kind=kind)


def stream(rows, random_seed):
    rng = random.Random(random_seed)
    groups = defaultdict(list)
    for r in rows:
        c = r["case"]
        groups[c.get("template") or parent_id(c["id"])].append(r)
    if not groups:
        raise ValueError("Empty training stratum")
    keys = list(groups)
    for bucket in groups.values():
        rng.shuffle(bucket)
    used = Counter()
    while True:
        rng.shuffle(keys)
        for k in keys:
            bucket = groups[k]
            yield bucket[used[k] % len(bucket)]
            used[k] += 1


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(RUN / "prepare.lock"):
        if (RUN / "manifest.json").exists():
            verify()
            return
        old = load(parent.RUN / "manifest.json")
        if digest(parent.RUN / "report.json") != digest(
            parent.external.ROOT
            / "docs/experiments/E005_posttraining/E005-1.23_report_20261202_001.json"
        ):
            raise ValueError("Unexpected parent results")
        t = load(transfer.RUN / "manifest.json")
        corpus_path = transfer.RUN / "corpus.json"
        if digest(corpus_path) != t["files"][str(corpus_path)]:
            raise ValueError("Training data changed")
        pools = load(corpus_path)
        cases = old["cases"]
        ids = {c["id"] for c in cases}
        texts = {c["question"] for c in cases}
        templates = {c["template"] for c in cases if c["dataset"] == "dcp"}
        items = []
        for ds in DATASETS:
            for i, r in enumerate(pools[ds]):
                c = r["case"]
                if (
                    parent_id(c["id"]) in ids
                    or c["question"] in texts
                    or (ds == "dcp" and c["template"] in templates)
                ):
                    raise ValueError("Train/test overlap")
                items.append((ds, r, i))
        tok = AutoTokenizer.from_pretrained(t["model"], local_files_only=True)
        records = defaultdict(list)
        counts = Counter()
        with ProcessPoolExecutor(max_workers=4) as pool:
            for ds, model, editor in pool.map(prep_row, items):
                for role, r in (("model", model), ("editor", editor)):
                    if not r:
                        continue
                    p, y = (
                        (model_prompt(r["case"]), target(r["gold"]))
                        if role == "model"
                        else (r["prompt"], r["target"])
                    )
                    out = len(tok.encode(y, add_special_tokens=False))
                    if out > 4095 or len(tok.encode(p)) + out + 128 > 8192:
                        counts[f"{ds}/{role}/overlength"] += 1
                        continue
                    records[ds, role].append(r)
                    counts[f"{ds}/{role}/" + r.get("kind", "total")] += 1
        files = {}

        def freeze(name, value):
            save(RUN / name, value)
            files[name] = digest(RUN / name)

        for role in ("model", "editor"):
            for ds in DATASETS:
                nlco = stream(records["nlco", role], seed(ds, "nlco", role))
                dcp = stream(records["dcp", role], seed(ds, "dcp", role))
                # Five DCP training templates should not dominate either adapter.
                interval = 8 if ds == "nlco" else 4
                freeze(
                    ds + "_" + role + ".json",
                    [
                        next(dcp if (j + 1) % interval == 0 else nlco)
                        for j in range(STEPS)
                    ],
                )
        freeze("cases.json", cases)
        # Only public prompts and frozen draft enter the GPU inference tree.
        anchors = {}
        for c in cases:
            p = transfer.path("inputs", c, "anchor")
            if digest(p) != t["files"][str(p)]:
                raise ValueError("Changed anchor")
            a = load(p)
            anchors[c["dataset"] + "/" + c["id"]] = {
                k: a.get(k) for k in ("model", "error")
            }
        freeze("anchors.json", anchors)
        for p in set(t["adapters"].values()) | set(t["judges"].values()):
            if digest(Path(p)) != t["files"][p]:
                raise ValueError("Changed checkpoint")
        save(
            RUN / "manifest.json",
            dict(
                code=parent.code(),
                source=sources(),
                files=files,
                counts=counts,
                model=t["model"],
                adapters=t["adapters"],
                judges=t["judges"],
                steps=STEPS,
            ),
        )
        print("READY", len(cases), dict(counts), flush=True)


def verify():
    m = load(RUN / "manifest.json")
    if m["source"] != sources() or any(
        digest(RUN / n) != h for n, h in m["files"].items()
    ):
        raise ValueError("Prepared binding changed")
    return m
