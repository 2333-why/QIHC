"""Bind the repeated-parent control to the original checkpoints and training steps."""

from collections import Counter
from pathlib import Path
from experiments.blind_transfer_v1 import common as blind, preflight, replay
from experiments.blind_training_v1 import data as student
from experiments.teacher_tokens_v1 import study as lengths
from qihc.experiment_runtime.storage import load, digest, worker_lock, value_digest

require = blind.require
OUT = blind.BASE / "results/E005-1.124_parents"
LOCK = OUT / "manifest.json"
TAGS = ("q32", "s17", "s29", "s43")
OLD = lengths.EQUAL / "E005-1.30/trained/nlco/original"
ADAPTER = "1a94bd9a28db8de167d300acb6b287d8d51fbfa9a475c88cb846cb8e471e7dfa"
BRIDGE = {
    17: "88092220a9530ce17204e03595790d66d743f11f0c55b7c70eaf00742ce1bbb2",
    29: "9d8b7c01cc9099440853b99af9c4857843dc475d417f84163a9bbcd5784a8094",
    43: "8a1657ca277e99ac17fa8675ede33cef3a3151a76f539256a4a78b24703bf26e",
}
M32 = "476736510ad4fa5643f1522d038328ee529d8cc598748c2cd01152587e31179a"
M4 = "91332997fd0439a81fb26ad63e7aa18e2a529036b4c65e3f35fd61b29cf1fc44"
CHECKS = {
    71: "ab818d9aee3716e96f1919443007333f3b1124d41face37a47cf5576837d202f",
    76: "262faa5753be3448d4c513ffefa00bde59f22c20c6bd3429054a747bdc61aa13",
}
DOC = Path(__file__).resolve().parents[2] / "docs/experiments/E005_posttraining"


def code():
    here = Path(__file__).parent
    names = [
        "data",
        "run",
        "analysis",
        "../pbit_joint_v1/run",
        "../posttraining_v1/engine",
        "../binary_language_v1/frozen",
        "../blind_training_v1/data",
        "../blind_transfer_v1/infer",
        "../blind_transfer_v1/preflight",
    ]
    return value_digest(
        [replay.version(), {f: digest(here / (f + ".py")) for f in names}]
    )


def folder(t):
    require(t in TAGS, "invalid arm")
    return OUT / t


def parent_map(rows):
    require(
        len(rows) == 360 and len(set(r["id"] for r in rows)) == 360,
        "row count or duplicate",
    )
    ids = [r["id"] for r in rows[:90]]
    index = {k: i for i, k in enumerate(ids)}
    keys = [r["id"].split("__", 1)[0] for r in rows]
    require(Counter(keys) == Counter({k: 4 for k in ids}), "parent assignment")
    result = [index[k] for k in keys]
    for i in range(90):
        suffix = [
            r["id"].split("__", 1)[1]
            for r, j in zip(rows[90:], result[90:], strict=True)
            if j == i
        ]
        require(
            sum(s.startswith("clamp_") for s in suffix) == 2
            and sum(s.startswith("cost_") for s in suffix) == 1,
            "variant types",
        )
    return result


def order(rows, s, large=False):
    mapping = parent_map(rows)
    original = student.schedule("equal", s)
    if large:
        require(s == 17, "historical order")
        z = original[:180]
        seq = (z * 3)[:450]
    else:
        seq = [mapping[i] for i in original]
    require(
        Counter(seq) == Counter({i: 5 for i in range(90)})
        and seq[:180] == original[:180],
        "matched updates",
    )
    return seq


def budget(rows, indices):
    p = sum(rows[i]["prefix"] for i in indices)
    t = sum(len(rows[i]["ids"]) + 1 for i in indices)
    return dict(steps=len(indices), prompt=p, target=t, student=p + t, reference=p + t)


def bridge(s):
    q = student.trained(s, "bridge")
    w = q / "adapter.pt"
    a = load(q / "complete.json")
    require(
        a["status"]["passed"] and a["sha"] == BRIDGE[s] == digest(w), "bridge adapter"
    )
    return w


def audit_large(rows):
    f = lengths.OUT / "report.json"
    require(
        digest(f) == M32 and digest(lengths.OUT / "rows.json") == load(f)["rows"],
        "32B accounting changed",
    )
    b = lengths.EQUAL / "manifest.json"
    require(digest(b) == lengths.FINGERPRINTS["equal"][1], "original training manifest")
    m = load(b)
    require(
        digest(Path(m["weights"]["judge_nlco"]))
        == load(f)["sources"]["adapters"]["bridge"],
        "32B bridge mismatch",
    )
    require(
        load(OLD / "binding.json")
        == dict(arm="original", dataset="nlco", manifest=digest(b)),
        "original binding",
    )
    st = load(OLD / "complete.json")
    require(
        st["passed"]
        and st["steps"] == 450
        and st["sha"] == ADAPTER == digest(OLD / "adapter.pt"),
        "T07",
    )
    src = load(lengths.OUT / "rows.json")["fresh"]
    byid = {r["case"]: r for r in src}
    require(set(byid) == {r["id"] for r in rows}, "training IDs")
    events = sorted((OLD / "steps").glob("*.json"))
    ids = []
    for k, (i, p) in enumerate(zip(order(rows, 17, True), events, strict=True)):
        h = load(p)
        require(int(p.stem) == k and h["case_id"] == rows[i]["id"], "T07 order")
        ids.append(h)
    require(
        sum(h["weighted_tokens"] for h in ids) == st["weighted_tokens"],
        "weighted positions",
    )
    return dict(
        augmented=lengths.summary(src),
        replayed=lengths.summary([byid[h["case_id"]] for h in ids]),
        logs=value_digest(ids),
        adapter=ADAPTER,
        weights=st["weighted_tokens"],
    )


def base_model(t):
    return blind.CHECKPOINTS["fresh"] if t == "q32" else student.SMALL


def batch(t):
    return 16 if t == "q32" else 64


def inputs():
    require(
        digest(student.LOCK) == M4 and digest(student.PARENT) == student.SHA,
        "teacher or student changed",
    )
    rows, cs = student.verify()
    require(
        len(cs) == 504 and Counter(c["dataset"] for c in cs) == blind.COUNT, "cohort"
    )
    return rows, cs


def schedule(tag, rows):
    require(tag in TAGS[1:], "student only")
    s = int(tag[1:])
    return dict(
        augmented=budget(rows, student.schedule("equal", s)),
        replayed=budget(rows, order(rows, s)),
        bridge=BRIDGE[s],
        order=value_digest(order(rows, s)),
    )


def prepare():
    from transformers import AutoTokenizer

    with worker_lock(OUT / "prepare.lock"):
        rows, cs = inputs()
        stats = {"q32": audit_large(rows)}
        for t in TAGS[1:]:
            s = int(t[1:])
            stats[t] = schedule(t, rows)
            bridge(s)
            prior = student.trained(s, "equal")
            old = load(prior / "complete.json")
            require(
                old["sha"] == digest(prior / "adapter.pt")
                and old["status"]["passed"]
                and old["status"]["weighted_tokens"] == 0,
                "student comparator",
            )
            binding = old["binding"]
            require(
                binding["order"] == value_digest(student.schedule("equal", s))
                and binding["parent"] == BRIDGE[s]
                and binding["lr"] == student.LR["equal"],
                "comparator training",
            )
        prompts = {}
        for lane, t in [(71, "q32"), (76, "s17")]:
            require(
                digest(preflight.lane_file(lane)) == CHECKS[lane], "prior preflight"
            )
            c = load(preflight.lane_file(lane))["binding"]
            path = base_model(t)
            require(
                preflight.model_id(path) == c["model"]
                and c["prompts"] == value_digest([preflight.prompt(a) for a in cs]),
                "model or prompts",
            )
            tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            ids = [preflight.encode(tok, a) for a in cs]
            require(max(map(len, ids)) == c["max_input"], "input length")
            prompts[str(lane)] = value_digest(ids)
        plan = dict(
            code=code(),
            inputs=digest(blind.MAN),
            source=student.SHA,
            shape=M4,
            tokens=M32,
            prompts=prompts,
            stats=stats,
        )
        print("READY", replay.sealed(LOCK, plan), flush=True)
        print(
            "STEPS",
            [
                (t, v["augmented"]["student"], v["replayed"]["student"])
                for t, v in stats.items()
            ],
        )


def verify():
    rows, cs = inputs()
    h = load(LOCK)
    require(
        h["code"] == code()
        and h["inputs"] == digest(blind.MAN)
        and h["source"] == student.SHA
        and h["shape"] == M4
        and h["tokens"] == M32,
        "plan changed",
    )
    return rows, cs, h


def fit_key(t):
    return dict(
        arm=t,
        stage="parent",
        manifest=digest(LOCK),
        lr=student.LR["equal"],
        seed=int(t[1:]),
        order=load(LOCK)["stats"][t]["order"],
        parent=BRIDGE[int(t[1:])],
    )


def weights(t):
    if t == "q32":
        p = OLD / "adapter.pt"
        require(digest(p) == ADAPTER, "large adapter")
        return p
    d = folder(t) / "train"
    v = load(d / "complete.json")
    require(
        v["binding"] == fit_key(t)
        and v["sha"] == digest(d / "adapter.pt")
        and v["status"]["passed"],
        "student adapter",
    )
    return d / "adapter.pt"


def config(t):
    return dict(
        tag=t, manifest=digest(LOCK), adapter=digest(weights(t)), batch=batch(t)
    )


if __name__ == "__main__":
    prepare()
