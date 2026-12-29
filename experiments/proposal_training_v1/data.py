"""Keep the supervision envelope separate from the test-only rejection diagnostic."""

from pathlib import Path
from experiments.blind_transfer_v1 import common as blind
from experiments.blind_transfer_v1.replay import sealed
from experiments.blind_training_v1 import data as parent
from experiments.rejected_states_v1 import run as prior
from qihc.experiment_runtime.storage import digest, load, value_digest, worker_lock

require = blind.require
OUT = blind.BASE / "results/E005-1.96_proposals"
TEACHER = prior.OUT / "train/frozen.json"
SOURCE = "440b64fde2442c68f7af538e2b2201eb837e6a1ba9e1e2aa81e38600686aea86"
SEEDS = {17: 101, 29: 211, 43: 307}
ARMS = {"proposal": "all", "visited": "visited"}
DATA = OUT / "masks.json"
LOCK = OUT / "manifest.json"


def folder(s, a):
    require(s in SEEDS and a in ARMS, "seed and arm")
    return OUT / str(s) / a


def scripts(*paths):
    return {k: digest(Path(__file__).parent / (k + ".py")) for k in paths}


def binding():
    require(
        tuple(SEEDS) == parent.RUNS and tuple(SEEDS.values()) == prior.SEEDS, "seed map"
    )
    require(
        digest(TEACHER) == SOURCE and digest(parent.PARENT) == parent.SHA,
        "training manifest",
    )
    return dict(
        parent=digest(parent.LOCK),
        source=SOURCE,
        examples=parent.SHA,
        code=scripts(
            "data", "../teacher_certificate_v1/score", "../pbit_joint_v1/modeling"
        ),
        seeds={str(k): v for k, v in SEEDS.items()},
    )


def verify():
    rows, cs = parent.verify()
    r = load(LOCK)
    require(
        r["binding"] == binding() and digest(DATA) == r["masks"], "locked supervision"
    )
    return rows, cs, load(DATA)


def derive(r, row, i, h, tok):
    from experiments.teacher_certificate_v1.score import mask
    from experiments.posttraining_v1.data import target

    p = prior.name("train", i)
    require(digest(p) == h, "teacher row")
    d = load(p)
    m, g = r["candidate"], r["gold"]
    require(
        d["meta"]["i"] == i
        and d["meta"]["id"] == row["id"] == r["case"]["id"]
        and d["meta"]["row"] == value_digest([m, g]),
        "example correspondence",
    )
    require(len(d["entries"]) == (3 if prior.supported(m, g) else 0), "trial count")
    ans = target(g)
    require(tok.encode(ans, add_special_tokens=False) == row["ids"], "tokenization")
    saved = {}
    for j, s in enumerate(SEEDS):
        e = d["entries"][j] if d["entries"] else {"all": [], "visited": []}
        marks = {a: sorted(mask(tok, ans, m, g, e[k])) for a, k in ARMS.items()}
        require(
            set(marks["visited"])
            <= set(marks["proposal"])
            <= set(range(len(row["ids"]))),
            "coverage inclusion",
        )
        saved[str(s)] = marks
    return saved


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(OUT / "prepare.lock"):
        if LOCK.exists():
            verify()
            print("READY", digest(LOCK), load(LOCK)["stats"])
            return
        rows, cs = parent.verify()
        parent.check_cases(cs)
        key = binding()
        records = load(parent.PARENT)["examples"]
        hashes = load(TEACHER)["hashes"]
        require(len(records) == len(hashes) == len(rows) == 360, "training source")
        tok = AutoTokenizer.from_pretrained(parent.SMALL, local_files_only=True)
        items = []
        for i, (r, row, h) in enumerate(zip(records, rows, hashes, strict=True)):
            items.append(derive(r, row, i, h, tok))
            if (i + 1) % 90 == 0:
                print("PREP", i + 1, flush=True)
        stats = {}
        for s in SEEDS:
            x = [v[str(s)] for v in items]
            counts = {
                a: dict(
                    tokens=sum(len(v[a]) for v in x),
                    examples=sum(bool(v[a]) for v in x),
                    weighted_steps_tokens=sum(
                        len(x[i][a]) for i in parent.schedule("guided", s)
                    ),
                )
                for a in ARMS
            }
            counts["changed"] = sum(v["proposal"] != v["visited"] for v in x)
            stats[str(s)] = counts
        v = sealed(DATA, items)
        sha = sealed(LOCK, dict(binding=key, masks=v, stats=stats))
        print("READY", sha, stats)


def bridge(s):
    require(s in SEEDS, "seed")
    t = parent.trained(s, "bridge")
    p = t / "adapter.pt"
    b = load(t / "complete.json")
    expected = dict(
        data=digest(parent.LOCK),
        code=parent.revision(["train.py"]),
        seed=s,
        arm="bridge",
        lr=parent.LR["bridge"],
        parent=digest(parent.trained(s, "sft") / "adapter.pt"),
        order=value_digest(parent.schedule("bridge", s)),
    )
    require(
        b["binding"] == expected and b["status"]["passed"] and b["sha"] == digest(p),
        "common bridge",
    )
    return p


def training_key(s, a):
    folder(s, a)
    return dict(
        seed=s,
        teacher_seed=SEEDS[s],
        arm=a,
        lr=parent.LR["guided"],
        parent=digest(bridge(s)),
        data=digest(LOCK),
        order=value_digest(parent.schedule("guided", s)),
        code=scripts("train", "../posttraining_v1/engine", "../pbit_joint_v1/run"),
    )


def config(s, a):
    t = folder(s, a) / "train"
    b = load(t / "complete.json")
    require(
        training_key(s, a) == b["binding"]
        and b["status"]["passed"]
        and b["sha"] == digest(t / "adapter.pt"),
        "training completion",
    )
    return dict(
        adapter=digest(t / "complete.json"),
        seed=s,
        arm=a,
        data=digest(LOCK),
        runner=scripts("train", "../binary_language_v1/frozen"),
        decode=blind.code(["preflight.py", "infer.py"]),
    )


if __name__ == "__main__":
    prepare()
