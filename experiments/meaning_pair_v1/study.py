"""Evaluate both meanings. The decision stage never loads a target assignment."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import gzip
import json
from pathlib import Path

from experiments.chain_test_v1 import study as core
from experiments.paper_evidence_v1.feedback import corrected
from experiments.paper_evidence_v1.questions import fields
from . import decode as gen
from .design import (
    TAGS,
    N,
    ROOT,
    SEEDS,
    prev,
    prior,
    inputs,
    need,
    load,
    digest,
    sealed,
    value_digest,
    worker_lock,
    LOCK,
)

PANEL = "7ff1e8843cd7b05ad84eb89cfb6fb620819c1f2bbb4f024284ae58059e4d11e2"
FROZEN = ROOT / "decisions/frozen.json"
REPORT = ROOT / "report.json"
METHODS = (*TAGS, "raw", "program", "blind", "reverse")


def verify(j, cs, block, header):
    cfg = gen.protocol(j)
    need(cfg == header["protocol"], "decoder")
    codes = header["files"]
    files = {}
    keys = {c["id"] for c in cs}
    need(
        set(block["programs"]) == keys
        and set(block["choices"]) == set(TAGS)
        and len(keys) == N,
        "predictions",
    )
    for tag in TAGS:
        z = block["choices"][tag]
        need(
            set(z) == keys
            and value_digest(
                dict(settings=cfg, tag=tag, choices=z, hash=value_digest(z))
            )
            == codes[tag],
            "choice hash",
        )
    choices = block["choices"]
    for c in cs:
        k = c["id"]
        r = block["programs"][k]
        need(
            r["settings"] == cfg
            and r["case_id"] == k
            and r["prompt_tokens"] > 0
            and 0 < r["completion_tokens"] <= 4096,
            "full request",
        )
        files[k] = value_digest(r)
        ln = choices["base"][k]["prompt"]
        need(ln > 0, "prompt")
        for t in TAGS:
            gen.validate_choice(choices[t][k], ln)
    need(
        value_digest(dict(settings=cfg, hashes=files)) == codes["program"],
        "full hashes",
    )


def source():
    need(digest(LOCK) == PANEL, "panel")
    h, cs = inputs()
    meta = load(gen.PROVENANCE)
    need(
        meta["panel"] == PANEL and meta["payload"] == digest(gen.PAYLOAD), "raw outputs"
    )
    payload = json.loads(gzip.decompress(gen.PAYLOAD.read_bytes()))
    rows = {}
    for j in (0, 1):
        subset = [c for c in cs if c["shard"] == j]
        block = payload[str(j)]
        verify(j, subset, block, meta["runs"][str(j)])
        for c in subset:
            k = c["id"]
            choices = {tag: block["choices"][tag][k] for tag in TAGS}
            rows[k] = dict(choices=choices, program=block["programs"][k])
    return cs, rows


def group_mask(c):
    (raw,) = (json.loads(s) for s in c["question"].splitlines() if s.startswith("{"))
    return sum(1 << i for i in raw["type Q"])


def decision(c, pred, physical):
    """Only the text-derived option selects the inverse coordinate map."""
    h = group_mask(c)
    guessed = {t: pred["choices"][t]["option"] ^ c["order"] for t in TAGS}
    guessed.update(blind=0, reverse=1 - guessed["fresh"])
    out = {tag: [v ^ (h if q else 0) for v in physical] for tag, q in guessed.items()}
    writer = pred["program"]["value"]
    model = writer["model"]
    need(prev.infer.parse(c, writer["raw"])["model"] == model, "reparse")
    a, b, kind = core.study.contract(c, model)
    if a is not None:
        need(corrected(c["question"], fields(a)) == (kind, fields(b)), "projection")
    for name, data in (("raw", a), ("program", b)):
        if data is None:
            out[name] = [None] * len(SEEDS)
        elif name == "program" and a == b:
            out[name] = out["raw"]
        else:
            block = core.f.engine.block(data)
            out[name] = [
                core.f.old.dynamics(data, block, c["graph"], seed, "gibbs")[1]
                for seed in SEEDS
            ]
    return dict(
        answers=out, parsed=int(model is not None), usable=int(a is not None), kind=kind
    )


def get_job(args):
    name, cs, physical, rows, config = args
    path = ROOT / "decisions" / (name + ".json")
    if path.is_file():
        output = core.f.read(path, config)
    else:
        output = {c["id"]: decision(c, rows[c["id"]], physical) for c in cs}
        sealed(path, dict(data=output, hash=value_digest(output), binding=config))
    need(set(output) == set(rows) and len(rows) == 2, "pair")
    for record in output.values():
        need(
            set(record["answers"]) == set(METHODS)
            and all(len(v) == len(SEEDS) for v in record["answers"].values()),
            "trial set",
        )
    return name, digest(path)


def jobs():
    cs, rows = source()
    other = load(core.SEAL)
    cfg = dict(
        panel=PANEL,
        stage=digest(Path(__file__)),
        reference=digest(core.SEAL),
        source=digest(gen.PROVENANCE),
        core=core.version(),
    )
    need(
        other["version"] == cfg["core"] and len(other["tracks"]) == N,
        "upstream version",
    )
    by_gid = {}
    for c in cs:
        by_gid.setdefault(c["graph"], []).append(c)
    need(set(by_gid) == set(other["tracks"]), "same panel")
    for name, pair in sorted(by_gid.items()):
        # Read only decisions of the task-aware compiler. These contain no optimum labels.
        track = core.file(name)
        need(digest(track) == other["tracks"][name], "upstream decisions")
        ledger = load(track)["data"]["compiler"]["trials"]
        need([v["seed"] for v in ledger] == list(SEEDS), "seeds")
        physical = [v["end"]["full"] for v in ledger]
        ids = {c["id"]: rows[c["id"]] for c in pair}
        binding = dict(
            cfg,
            graph=name,
            predictions=value_digest(ids),
            canonical=value_digest(physical),
        )
        yield name, pair, physical, ids, binding


def replay(workers):
    ledger = {}
    items = list(jobs())
    with ProcessPoolExecutor(workers) as pool:
        for name, h in pool.map(get_job, items):
            need(name not in ledger, "duplicate")
            ledger[name] = h
            if len(ledger) % 12 == 0:
                print("PAIRS", len(ledger), flush=True)
    need(len(ledger) == N, "all decisions")
    print("FROZEN", sealed(FROZEN, dict(stage=digest(Path(__file__)), rows=ledger)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["replay", "score", "export"])
    p.add_argument("--workers", type=int, default=6)
    o = p.parse_args()
    need(1 <= o.workers <= 16, "workers")
    with worker_lock(ROOT / "stage.lock"):
        if o.action == "replay":
            replay(o.workers)
        else:
            from . import report

            {"score": report.score, "export": report.export}[o.action]()
