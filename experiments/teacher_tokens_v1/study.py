"""Reconstruct the training streams for the frozen Qwen3-32B adapters.

No network weights are loaded. The counts below describe scheduled sequences.
They do not measure training FLOPs, precomputation, retries, or generation.
"""

import random
from pathlib import Path

from experiments.blind_transfer_v1.common import (
    BASE,
    OLD,
    PARENT,
    digest,
    load,
    require,
    value_digest,
    worker_lock,
)
from experiments.blind_transfer_v1.replay import sealed

RESULTS = BASE / "results"
SFT = RESULTS / "E005-1.7_eight"
BRIDGE = RESULTS / "E005-1.14_four"
STACK = RESULTS / "E005-1.19_pbit_stack"
EQUAL = RESULTS / "E005-1.28-30_paper"
OUT = RESULTS / "E005-1.119_teacher_tokens"

FINGERPRINTS = {
    "sft": (
        SFT / "prepared.json",
        "b4217f818153e1fffd15fe58ddf4f69a96183bb529bd9497319ed98f1be55f25",
    ),
    "bridge": (
        BRIDGE / "manifest.json",
        "b240f8c11ab3e19727cb4ed273edd0d4d875eb346a28cca7ba48784e7fb2867b",
    ),
    "fresh": (
        STACK / "manifest.json",
        "13764747054da81ae31922d5886d9b8f04f8951c90df9219dcc38a13a16d36e0",
    ),
    "equal": (
        EQUAL / "manifest.json",
        "321cffff5aa7afa59b5f220cd61afb58c2f79dea58cf7e64f655328df5cb6ac1",
    ),
    "confirm": (OLD / "manifest.json", PARENT),
}
TRAIN = "1151d63de6d7577e407047fe4002efa94b6fa6db2c36811447ad2255ebf40add"
CORPUS = "564a763dbeefbdd93619dacce8a046823c1e6269c41d3be7e3e84478b98c9474"
CONTROL = "f1806ee5644f10ed12255ebb9153691c5a352e250d9fecae1b85bfb78ba234ba"


def epochs(n, k):
    # learn.work, run.order_for and paper_v1.gpu.order all use seed 17 here.
    order = []
    for epoch in range(k):
        block = list(range(n))
        random.Random(17 + epoch).shuffle(block)
        order.extend(block)
    return order


def schedule(stage):
    if stage == "sft":
        return epochs(90, 3)
    require(stage in ("bridge", "fresh", "equal"), "unknown stage")
    suffix = [] if stage == "bridge" else [90 + i for i in epochs(270, 1)]
    return epochs(90, 2) + suffix


def summary(records):
    result = dict(steps=len(records))
    for key in ("prompt", "target", "reference"):
        result[key] = sum(row[key] for row in records)
    result["student"] = result["prompt"] + result["target"]
    result["forward"] = result["student"] + result["reference"]
    return result


def step_record(k, stage, cid, history, prompt, target):
    require(0 < prompt and 0 < target and prompt + target <= 32768, "context")
    if stage == "sft":
        require(history["step"] == k and "anchor" in history, "SFT order")
    else:
        require(cid == history["case_id"], "step identity")
        if stage == "equal":
            require(history["weighted_tokens"] == 0, "equal")
        if stage == "bridge":
            require(history["pair"] is False, "bridge uses only NLL")
    ref = prompt + target if stage in ("fresh", "equal") else 0
    return dict(step=k, case=cid, prompt=prompt, target=target, reference=ref)


def bound_data():
    for p, h in FINGERPRINTS.values():
        require(digest(p) == h, p.name)
    a, b, c, e, g = [load(p) for p, _ in FINGERPRINTS.values()]
    require(a["model"] == b["model"] == c["model"] == e["model"] == g["model"], "model")
    model = Path(g["model"])
    require(model == BASE / "models/Qwen3-32B", "checkpoint")
    tmap = {}
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
    ):
        h = digest(model / name)
        require(g["model_files"][name][1] == h and c["model_files"][name] == h, name)
        for files in (a["files"], b["model_files"]):
            if name == "merges.txt":
                # The older manifests bind tokenizer.json but omit this redundant file.
                continue
            require([r["sha256"] for r in files if r["path"] == name] == [h], name)
        tmap[name] = h
    source = dict(
        tokenizer=tmap,
        manifests={k: h for k, (_, h) in FINGERPRINTS.items()},
        train=TRAIN,
        corpus=CORPUS,
        control=CONTROL,
        adapters={},
    )
    paths = {k: Path(g["weights"][k]) for k in ("sft", "fresh", "equal")}
    paths["bridge"] = Path(c["checkpoints"]["nlco"])
    require(
        str(paths["bridge"]) == e["weights"]["judge_nlco"]
        and str(paths["sft"]) == b["adapter"],
        "links",
    )
    for k, path in paths.items():
        h = digest(path)
        if k == "bridge":
            require(
                c["files"][str(path)] == h == e["files"][str(path)], "bridge parent"
            )
        else:
            require(h == g["hashes"][k], k)
        if k == "sft":
            require(h == b["dependencies"][str(path)], "sft parent")
            done = load(path.parent / "done.json")
            require(done["method"] == "sft" and done["seed"] == 17, "SFT")
        else:
            binding = load(path.parent / "binding.json")
            require(binding["manifest"] == source["manifests"][k], "training binding")
            if k == "fresh":
                require(
                    binding["corpus"] == CORPUS and binding["arm"] == "nlco",
                    "stack binding",
                )
            if k == "bridge":
                require(
                    binding["arm"] == "weighted"
                    and binding["evidence"] == digest(BRIDGE / "ready.json"),
                    "bridge binding",
                )
            if k == "equal":
                require(
                    binding["arm"] == "equal" and binding["dataset"] == "nlco",
                    "control binding",
                )
        source["adapters"][k] = h

    require(
        digest(SFT / "train.json")
        == digest(BRIDGE / "inputs/train.json")
        == b["inputs"]["train.json"]
        == TRAIN,
        "source",
    )
    require(digest(STACK / "training.json") == CORPUS, "stack corpus")
    train = load(SFT / "train.json")
    groups = []
    for p, h in load(STACK / "training.json")["files"].items():
        require(digest(Path(p)) == h, "training record")
        groups.append(load(Path(p))["modeling"])
    sequence = [r[0] for r in groups] + [x for r in groups for x in r[1:]]
    ctl = EQUAL / "nlco_train.json"
    require(digest(ctl) == e["files"][str(ctl)] == CONTROL, "control corpus")
    items = load(ctl)
    require(
        len(train) == items["n"] == len(groups) == 90
        and len(sequence) == len(items["examples"]) == 360,
        "counts",
    )
    for i, (x, y) in enumerate(zip(sequence, items["examples"], strict=True)):
        require(
            x["case"] == y["case"] and x["gold"] == y["gold"], "input/target equality"
        )
        if i < 90:
            require(
                train[i]["case"] == x["case"] and train[i]["gold"] == x["gold"],
                "shared training set",
            )
    return model, a["packages"]["transformers"], paths, train, sequence, source


def run():
    from experiments.posttraining_v1.data import target
    from experiments.posttraining_v1.engine import Engine
    from qihc.modeling.active_protocol_v2 import model_prompt
    from qihc.modeling.backend import LocalModel
    from transformers import AutoTokenizer
    import transformers
    import tokenizers

    model, version, paths, train, sequence, source = bound_data()
    require(transformers.__version__ == version, "transformers revision")
    source.update(transformers=version, tokenizers=tokenizers.__version__)
    # Use exactly the original prompt and target paths without loading a GPU model.
    backend = object.__new__(LocalModel)
    backend.processor = None
    backend.tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    engine = object.__new__(Engine)
    engine.local = backend
    engine.tok = backend.tokenizer
    lengths = []
    seen = set()
    for i, x in enumerate(sequence):
        cid = x["case"]["id"]
        require(cid not in seen, "duplicate")
        seen.add(cid)
        answer = target(x["gold"])
        if i < 90:
            require(answer == train[i]["answer"], "exact target text")
        prefix = engine.prefix(model_prompt(x["case"]))
        labels = engine.encode(answer) + [engine.tok.eos_token_id]
        lengths.append((cid, len(prefix), len(labels), value_digest([prefix, labels])))
    source["streams"] = value_digest(lengths)
    rows = {}
    source["logs"] = {}
    for stage in ("sft", "bridge", "fresh", "equal"):
        hist = sorted((paths[stage].parent / "steps").glob("*.json"))
        order = schedule(stage)
        require(len(order) == len(hist), "incomplete: " + stage)
        logs = []
        recs = []
        for k, (i, p) in enumerate(zip(order, hist, strict=True)):
            require(int(p.stem) == k, "step sequence")
            cid, prompt, n, _ = lengths[i]
            logs.append(load(p))
            recs.append(step_record(k, stage, cid, logs[-1], prompt, n))
        source["logs"][stage] = value_digest(logs)
        rows[stage] = recs
        print(stage, summary(recs), flush=True)
    require(rows["equal"] == rows["fresh"], "identical pair")
    counts = {k: summary(w) for k, w in rows.items()}
    for stage in ("fresh", "equal"):
        counts[stage + "_path"] = summary(rows["sft"] + rows["bridge"] + rows[stage])
    h = sealed(OUT / "rows.json", rows)
    result = dict(
        id="E005-1.119",
        mode="scheduled_reconstruction",
        sources=source,
        rows=h,
        counts=counts,
    )
    print("report", sealed(OUT / "report.json", result), flush=True)


if __name__ == "__main__":
    with worker_lock(OUT / "worker.lock"):
        run()
