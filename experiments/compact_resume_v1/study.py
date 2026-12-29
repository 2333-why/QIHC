"""CPU preparation and optional later continuation of the two locked panels.

The archive is always read-only. Only the three unfinished lanes can decode.
"""

import argparse
from pathlib import Path
import time

from experiments.binary_language_v1 import analyze, common, frozen, infer, notation
from experiments.binary_validation_v1 import study as q32
from experiments.blind_transfer_v1 import common as base
from experiments.blind_transfer_v1.replay import sealed
from experiments.token_accounting_v1.study import ROOT
from qihc.experiment_runtime.storage import digest, load, value_digest, worker_lock
from experiments.contract_feedback_v1.archive import require

DEST = ROOT / "E005-1.95-121_continuation"
SOURCE_L = ROOT / "E005-1.95_binary"
SOURCE_Q = ROOT / "E005-1.121_binary32"
LEDGER = ROOT / "E005-1.120_sensitivity/stored_calls.json"
LOCK = "b1a274c3087e3d0788975022a7b9cfe9ecc26606d0d2be703253ffc155f95c7f"
REPORTS = {
    "a": "e565886e0fd897179123097cc9c5d04d7d55980f24e22461af59addec37076cf",
    "qwen4": "7c97c7001a632ff720d031bd7db9aa7a08fac4229d763ae3c4cd9b69e8bafe9b",
    "qwen25": "832a54259ce0ff7c5b83cb554d3ba9f44431d1961d2bd9011f4fe1a9414d98e9",
}
LANES = ("llama", "b", "c")
EXPECTED = {"llama": [19], "b": [2], "c": [1, 2]}


def check_root():
    require(DEST.resolve().parent == ROOT.resolve() and not DEST.is_symlink(),
            "isolated continuation directory")
    require(all(not p.is_symlink() for p in DEST.rglob("*")), "linked destination")
    require(digest(LEDGER) == LOCK, "cutoff inventory")


def stage(src, dst, expected):
    require(src.resolve() != dst.resolve(), "destination aliases source")
    require(digest(src) == expected, "source changed: " + src.name)
    if not dst.exists():
        sealed(dst, load(src))
    require(digest(dst) == expected, "copy mismatch: " + dst.name)


def missing_batches(blocks, completed):
    ids = [k for b in blocks for k in b]
    require(len(set(ids)) == len(ids) and set(completed) <= set(ids), "batch coverage")
    missing = []
    for j, b in enumerate(blocks):
        count = sum(k in completed for k in b)
        require(count in (0, len(b)), "partial original batch")
        if not count:
            missing.append(j)
    return missing


def seed_files(tag, ledger):
    if tag == "llama":
        sources = [(SOURCE_L / "llama", ledger["llama"]),
                   (SOURCE_L / "llama-tail-v1/batch-20", ledger["llama_tail"])]
    else:
        sources = [(SOURCE_Q / tag, ledger[tag])]
    files = {}
    for root, data in sources:
        for row in data:
            i = row["id"]
            require(i not in files and Path(i).name == i, "duplicate or invalid ID")
            files[i] = (root / "predictions" / (i + ".json"), row["sha"])
    return files


def blocks_for(cases, lengths, size):
    require(len(cases) == len(lengths), "prompt coverage")
    keys = sorted(zip(lengths, [c["id"] for c in cases]))
    ids = [i for _, i in keys]
    return [ids[i:i+size] for i in range(0, len(ids), size)]


def verify_seed(tag, ledger):
    files = seed_files(tag, ledger)
    for i, (_, sha) in files.items():
        require(digest(DEST / tag / "predictions" / (i + ".json")) == sha,
                "seed changed: " + i)


def prepare():
    from transformers import AutoTokenizer
    check_root()
    ledger = load(LEDGER)
    plans = {}
    with worker_lock(DEST / "prepare.lock"):
        for tag, sha in REPORTS.items():
            root = (SOURCE_Q if tag == "a" else SOURCE_L) / tag
            stage(root / "report.json", DEST / tag / "report.json", sha)
            r = load(root / "report.json")
            for kind in ("decisions", "predictions"):
                path = kind + "/frozen.json"
                stage(root / path, DEST / tag / path, digest(root / path))
            decisions = DEST / tag / "decisions/frozen.json"
            require(digest(decisions) == r.get("decisions", r.get("source")),
                    "inconsistent decision manifest")
            if tag == "a":
                require(r["predictions"] == digest(DEST / tag / "predictions/frozen.json"),
                        "unchanged primary panel")
            else:
                _, cs = common.inputs(tag)
                _, key = frozen.manifest(DEST / tag, infer.settings(tag), cs)
                require(load(decisions)["binding"] == key, "earlier model versions")
        root, cs, key = infer.verify("llama")
        tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
        ids = [notation.encode(tok, c) for c in cs]
        chk = load(common.check("llama"))
        require(key == chk["key"] and value_digest(ids) == chk["tokenized"],
                "Llama prompts")
        batches = blocks_for(cs, list(map(len, ids)), 24)
        original = load(SOURCE_L / "llama-tail-v1/plan.json")
        require(original["batches"] == batches, "Llama batch order")
        qtok = AutoTokenizer.from_pretrained(q32.plan.check_model(), local_files_only=True)
        for tag in LANES:
            if tag == "llama":
                cfg = infer.settings(tag)
                require(cfg == original["settings"], "Llama settings")
            else:
                _, cs, cfg = q32.inputs(tag)
                tokenized = q32.encoded(qtok, cs)
                require(value_digest(tokenized) == load(q32.CHECK)["tokens"][tag],
                        "Qwen prompts")
                batches = blocks_for(cs, list(map(len, tokenized)), 48)
            files = seed_files(tag, ledger)
            missing = missing_batches(batches, files)
            require(missing == EXPECTED[tag], "different cutoff snapshot")
            for i, (p, sha) in files.items():
                dst = DEST / tag / "predictions" / (i + ".json")
                stage(p, dst, sha)
                a = load(dst)
                require(a["case_id"] == i and a["settings"] == cfg, "prediction")
            plans[tag] = dict(loaded=len(files), missing_batches=missing,
                              remaining=sum(len(batches[j]) for j in missing),
                              order=value_digest(batches), settings=value_digest(cfg))
        out = dict(ledger=LOCK, reports=REPORTS, plans=plans, code=digest(Path(__file__)))
        print("READY", sealed(DEST / "ready.json", out), plans)


def status():
    for t in LANES:
        print(t, *frozen.status(DEST / t))


def route(task, tag, end=None):
    targets = q32.OUT, infer.OUT, analyze.OUT, base.STOP
    try:
        return dispatch(task, tag, end)
    finally:
        q32.OUT, infer.OUT, analyze.OUT, base.STOP = targets


def dispatch(task, tag, end):
    check_root()
    r = load(DEST / "ready.json")
    require(r["ledger"] == LOCK and r["code"] == digest(Path(__file__)), "prepare first")
    if task == "status":
        return status()
    # These entry points read the original pinned checks but write only under DEST.
    q32.OUT = DEST
    infer.OUT = DEST
    analyze.OUT = DEST
    if task == "summarize":
        needed = ("a", "b", "c") if tag == "q32" else ("qwen4", "qwen25", "llama")
        for k in needed:
            require((DEST / k / "report.json").exists(), "missing full report: " + k)
            if k in REPORTS:
                require(digest(DEST / k / "report.json") == REPORTS[k], "old report")
        with worker_lock(DEST / ("summary-" + tag + ".lock")):
            return q32.summarize("all") if tag == "q32" else analyze.summarize()
    require(tag in LANES, "unknown or complete lane")
    verify_seed(tag, load(LEDGER))
    folder = DEST / tag
    done = folder / "predictions/frozen.json"
    if task == "gpu":
        if done.exists():
            print("Already sealed", tag)
            return
        require(end is not None and end > time.time() + 30, "explicit new job window")
        import torch
        require("H200" in torch.cuda.get_device_name(0), "H200")
        # Process-local time limit on the new run only. The launcher enforces it too.
        base.STOP = end
        return infer.run(tag) if tag == "llama" else q32.gpu(tag)
    require(task == "score" and done.is_file(), "refuse partial scoring")
    if tag != "llama":
        return q32.score(tag)
    _, cs = common.inputs(tag)
    cfg = infer.settings(tag)
    frozen.replay(folder, cfg, cs)
    frozen.report(folder, cfg, cs)


def main():
    cmd = argparse.ArgumentParser()
    sub = cmd.add_subparsers(dest="task", required=True)
    for key in ("prepare", "status"):
        sub.add_parser(key)
    for key in ("gpu", "score"):
        s = sub.add_parser(key)
        s.add_argument("tag", choices=LANES)
        if key == "gpu":
            s.add_argument("end", type=int)
    sub.add_parser("summarize").add_argument("tag", choices=("llama", "q32"))
    args = cmd.parse_args()
    if args.task == "prepare":
        return prepare()
    route(args.task, getattr(args, "tag", None), getattr(args, "end", None))


if __name__ == "__main__":
    main()
