"""Teacher records, split integrity and matched per-token loss weights."""

from pathlib import Path
import random
from qihc.experiment_runtime.pbit_control import seed
from qihc.experiment_runtime.storage import value_digest, digest, load, worker_lock
from qihc.modeling.active_protocol_v2 import model_prompt
from experiments.blind_transfer_v1.common import BASE, MAN, CHECKPOINTS, inputs, require
from experiments.blind_transfer_v1.preflight import lane_file, model_id, prompt
from experiments.blind_transfer_v1.replay import sealed

OUT = BASE / "results/E005-1.78_student"
PARENT = BASE / "results/E005-1.28-30_paper/nlco_train.json"
SHA = "f1806ee5644f10ed12255ebb9153691c5a352e250d9fecae1b85bfb78ba234ba"
SMALL = CHECKPOINTS["qwen4"]
DATA = OUT / "supervision.json"
LOCK = OUT / "manifest.json"
RUNS = (17, 29, 43)
ARMS = ("sft", "guided", "equal", "shuffle")
LR = {"sft": 2e-5, "bridge": 5e-6, "guided": 2.5e-6, "equal": 2.5e-6, "shuffle": 2.5e-6}


def revision(files):
    return {f: digest(Path(__file__).with_name(f)) for f in files}


def schedule(stage, s):
    require(stage in LR and s in RUNS, "unknown run")
    seq = []
    for step in range(3 if stage == "sft" else 2):
        group = list(range(90))
        random.Random(s + step).shuffle(group)
        seq.extend(group)
    if stage not in ("sft", "bridge"):
        extra = list(range(90, 360))
        random.Random(s).shuffle(extra)
        seq.extend(extra)
    return seq


def weights(row, stage, s):
    require(stage in LR and s in RUNS, "unknown arm")
    w = [1.0] * len(row["ids"])
    if stage in ("guided", "shuffle"):
        for j in row["up"]:
            w[j] = 2.0
        if stage == "shuffle":
            random.Random(seed("locate", s, row["id"])).shuffle(w)
    return w + [1.0]


def encode_train(r, tok):
    from experiments.posttraining_v1.data import target
    from experiments.pbit_joint_v1.modeling import token_weights

    ans = target(r["gold"])
    ids = tok.encode(ans, add_special_tokens=False)
    w = token_weights(tok, ans, r["candidate"], r["gold"], r["cards"])
    require(len(w) == len(ids) > 0 and set(w) <= {1.0, 2.0}, "token mask")
    p = model_prompt(r["case"])
    n = len(
        tok.apply_chat_template(
            [dict(role="user", content=p)],
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=False,
        )
    )
    require(0 < len(ids) + n + 1 <= 32768, "training context")
    return dict(
        id=r["case"]["id"],
        prompt=p,
        prefix=n,
        ids=ids,
        up=[j for j, z in enumerate(w) if z > 1],
    )


def check_cases(cs):
    check = load(lane_file(76))["binding"]
    require(
        check["model"] == model_id(SMALL) and check["inputs"] == digest(MAN), "base"
    )
    require(check["prompts"] == value_digest([prompt(c) for c in cs]), "prompts")


def verify():
    _, cs = inputs()
    lock = load(LOCK)
    require(
        lock["teacher"] == SHA
        and lock["parent"] == digest(MAN)
        and lock["base"] == digest(lane_file(76)),
        "parent",
    )
    require(
        lock["data"] == digest(DATA) and lock["code"] == revision(["data.py"]),
        "training inputs",
    )
    return load(DATA), cs


def prepare():
    from transformers import AutoTokenizer
    from experiments.intervention_replay_v1.shared import version

    with worker_lock(OUT / "prepare.lock"):
        if LOCK.exists():
            rows, cs = verify()
            print("READY", len(rows), len(cs), digest(LOCK))
            return
        require(digest(PARENT) == SHA, "supervision source")
        frozen = load(PARENT)
        records = frozen["examples"]
        require(len(records) == 360 and frozen["n"] == 90, "parents")
        _, cs = inputs()
        check_cases(cs)
        ids = [r["case"]["id"] for r in records]

        def norm(s):
            return " ".join(s.lower().split())

        texts = {norm(r["case"]["question"]) for r in records}
        require(
            len(set(ids)) == 360 and not set(ids).intersection(c["id"] for c in cs),
            "ids",
        )
        require(not texts.intersection(norm(c["question"]) for c in cs), "wording")
        tok = AutoTokenizer.from_pretrained(SMALL, local_files_only=True)
        rows = []
        for i, r in enumerate(records, 1):
            rows.append(encode_train(r, tok))
            if i % 90 == 0:
                print("prepared", i, flush=True)
        stats = dict(
            weighted=sum(bool(r["up"]) for r in rows),
            tokens=sum(len(r["up"]) for r in rows),
            output=sum(len(r["ids"]) for r in rows),
            max_context=max(len(r["ids"]) + r["prefix"] + 1 for r in rows),
        )
        require(
            stats == dict(weighted=304, tokens=22184, output=239523, max_context=5927),
            "mask statistics",
        )
        sha = sealed(DATA, rows)
        sealed(
            LOCK,
            dict(
                revision=version(),
                teacher=SHA,
                code=revision(["data.py"]),
                parent=digest(MAN),
                base=digest(lane_file(76)),
                data=sha,
                stats=stats,
            ),
        )
        print("READY", len(rows), len(cs), stats, digest(LOCK))


def run(s):
    require(s in RUNS, "seed")
    return OUT / str(s)


def trained(s, a):
    require(a in LR, "stage")
    return run(s) / "train" / a


def paths(s, a):
    require(a in ARMS, "arm")
    return run(s) / "predictions" / a


if __name__ == "__main__":
    prepare()
