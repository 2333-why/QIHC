"""Use exactly the frozen teacher data and the unadapted Llama evaluation template."""

from pathlib import Path
from experiments.blind_training_v1 import data as student
from experiments.blind_transfer_v1 import common as blind
from experiments.blind_transfer_v1.preflight import encode, prompt, lane_file, model_id
from experiments.blind_transfer_v1.replay import sealed
from qihc.experiment_runtime.storage import digest, load, worker_lock, value_digest

require = blind.require
OUT = blind.BASE / "results/E005-1.101_llama"
MODEL = blind.CHECKPOINTS["llama"]
ARMS = ("guided", "sft", "equal")
STAGES = ("sft", "bridge", "guided", "equal")
SEED = 17
DATA = OUT / "supervision.json"
LOCK = OUT / "manifest.json"


def code(*names):
    return {n: digest(Path(__file__).parent / (n + ".py")) for n in names}


def folder(a):
    require(a in ARMS, "arm")
    return OUT / a


def trained(a):
    require(a in STAGES, "stage")
    return OUT / "train" / a


def binding(cs):
    base = lane_file(72)
    c = load(base)["binding"]
    require(
        digest(student.PARENT) == student.SHA and c["model"] == model_id(MODEL),
        "model or teacher",
    )
    require(
        c["inputs"] == digest(blind.MAN)
        and c["prompts"] == value_digest([prompt(v) for v in cs]),
        "modeling prompt",
    )
    return dict(
        teacher=student.SHA,
        evaluation=digest(blind.MAN),
        unadapted=digest(base),
        code=code(
            "data",
            "../blind_training_v1/data",
            "../pbit_joint_v1/modeling",
            "../blind_transfer_v1/preflight",
        ),
    )


def verify():
    _, cs = blind.inputs()
    m = load(LOCK)
    require(m["binding"] == binding(cs) and digest(DATA) == m["data"], "manifest")
    return load(DATA), cs


def prefix(tok, text):
    return tok.apply_chat_template(
        [dict(role="user", content=text)],
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
    )


def prepare():
    from transformers import AutoTokenizer, AutoConfig
    from experiments.intervention_replay_v1.shared import version

    with worker_lock(OUT / "prepare.lock"):
        if LOCK.is_file():
            verify()
            print("READY", digest(LOCK), load(LOCK)["stats"])
            return
        _, cs = blind.inputs()
        key = binding(cs)
        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        cfg = AutoConfig.from_pretrained(MODEL, local_files_only=True)
        require(
            cfg.model_type == "llama"
            and cfg.attention_dropout == 0
            and cfg.num_hidden_layers == 32
            and cfg.hidden_size == 4096
            and tok.eos_token_id == 128009
            and tok.bos_token_id == 128000,
            "architecture",
        )
        rec = load(student.PARENT)["examples"]
        require(
            len(rec) == 360
            and not {r["case"]["id"] for r in rec}.intersection(c["id"] for c in cs),
            "examples",
        )
        items = []
        for i, r in enumerate(rec):
            row = student.encode_train(r, tok)
            x = prefix(tok, row["prompt"])
            require(
                len(x) == row["prefix"]
                and x[0] == tok.bos_token_id
                and x.count(tok.bos_token_id) == 1,
                "prefix",
            )
            items.append(row)
            if (i + 1) % 90 == 0:
                print("PREP", i + 1, flush=True)
        hashes = value_digest([encode(tok, c) for c in cs])
        stats = dict(
            marked=sum(bool(r["up"]) for r in items),
            positions=sum(len(r["up"]) for r in items),
            targets=sum(len(r["ids"]) for r in items),
            maximum=max(r["prefix"] + 1 + len(r["ids"]) for r in items),
        )
        require(
            stats["marked"] == 304 and stats["maximum"] <= 32768,
            "teacher coverage or context",
        )
        sha = sealed(DATA, items)
        print(
            "READY",
            sealed(
                LOCK,
                dict(
                    version=version(),
                    binding=key,
                    stats=stats,
                    prompts=hashes,
                    data=sha,
                ),
            ),
            stats,
        )


def train_key(a):
    t = trained(a)
    p = {"sft": None, "bridge": "sft", "guided": "bridge", "equal": "bridge"}[a]
    sha = None
    if p:
        parent = trained(p)
        f = load(parent / "complete.json")
        sha = digest(parent / "adapter.pt")
        require(
            f["binding"] == train_key(p) and f["status"]["passed"] and f["sha"] == sha,
            "initial state",
        )
    return dict(
        seed=SEED,
        arm=a,
        data=digest(LOCK),
        parent=sha,
        lr=student.LR[a],
        order=value_digest(student.schedule(a, SEED)),
        code=code(
            "train",
            "../posttraining_v1/engine",
            "../pbit_joint_v1/run",
            "../blind_training_v1/data",
        ),
    )


def config(a):
    t = trained(a)
    f = load(t / "complete.json")
    require(
        f["binding"] == train_key(a)
        and f["status"]["passed"]
        and f["sha"] == digest(t / "adapter.pt"),
        "adapter",
    )
    return dict(
        arm=a,
        seed=SEED,
        training=digest(t / "complete.json"),
        prompts=digest(LOCK),
        decode=code(
            "train", "../binary_language_v1/frozen", "../blind_transfer_v1/infer"
        ),
    )


if __name__ == "__main__":
    prepare()
