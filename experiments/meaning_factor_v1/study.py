"""Separate frozen display cuts, model-selected switch coordinates and independent scoring."""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import gzip
import json
import argparse
from pathlib import Path

from experiments.meaning_pair_v1 import study as legacy
from experiments.meaning_pair_v1.study import core, fields, corrected, group_mask
from . import design as d, decode as gpu
from .design import (
    ROOT,
    LOCK,
    TAGS,
    QUERY,
    N,
    SEEDS,
    OUTS,
    inputs,
    load,
    need,
    digest,
    value_digest,
    sealed,
    worker_lock,
)

PANEL = "c86c6be57c5d79b81d8f063930c704758c4b09a12d0247a062cf830438c68e5a"
REFERENCE = "f151c51365e8d43e5e4a9c8028d1209c4fa203f0e9d1d6bb67c505e054ee6806"
PHYSICAL = ROOT / "display.json"
FROZEN = ROOT / "frozen.json"
REPORT = ROOT / "report.json"
BASE = tuple("base_" + k for k in OUTS)
VIEWS = (*OUTS, *BASE)
METHODS = (*VIEWS, "program", "raw", "blind", "first", "reverse")
TRUTH = "known"


def version():
    return dict(
        panel=PANEL,
        code=digest(Path(__file__)),
        engine=core.version(),
        seeds=list(SEEDS),
    )


def search(name, model):
    if model is None:
        return [None] * len(SEEDS)
    block = core.f.engine.block(model)
    masks = [int(core.f.old.dynamics(model, block, name, z, "gibbs")[1]) for z in SEEDS]
    return masks


def compiled(c):
    m, b, _ = core.study.contract(c, core.compiler(c))
    need(m is not None and m == b, "physical objective")
    return c["graph"], search(c["graph"], b)


def display(workers):
    need(digest(LOCK) == PANEL, "frozen prompts")
    conf = version()
    _, gs, cs = inputs()
    cases = {c["graph"]: c for c in cs}
    if PHYSICAL.is_file():
        read_display(gs)
        print("PHYSICAL", digest(PHYSICAL))
        return
    with ProcessPoolExecutor(workers) as pool:
        data = {}
        for g, answers in pool.map(compiled, [cases[k] for k in sorted(cases)]):
            need(g not in data, "duplicate")
            data[g] = answers
            if len(data) % 48 == 0:
                print("DISPLAY", len(data), flush=True)
    need(len(data) == N, "template total")
    print(
        "PHYSICAL",
        sealed(PHYSICAL, dict(binding=conf, data=data, hash=value_digest(data))),
    )


def read_display(gs):
    sealed_data = core.f.read(PHYSICAL, version())
    need(set(sealed_data) == set(gs), "display coverage")
    for name, masks in sealed_data.items():
        need(
            len(masks) == len(SEEDS)
            and all(type(v) is int and 0 <= v < 2 ** gs[name]["n"] for v in masks),
            "display range",
        )
    return sealed_data


def source(cs):
    header = load(gpu.SOURCES)
    need(
        digest(LOCK) == PANEL == header["panel"]
        and header["payload"] == digest(gpu.PAYLOAD),
        "sources",
    )
    raw = json.loads(gzip.decompress(gpu.PAYLOAD.read_bytes()))
    out = {}
    for j in (0, 1):
        chunk = raw[str(j)]
        cfg = gpu.protocol(j)
        info = header["runs"][str(j)]
        need(cfg == info["settings"], "server revision")
        choices = chunk["choices"]
        selected = [c for c in cs if c["shard"] == j]
        need(
            len(selected) == N
            and len(chunk["programs"]) == N
            and set(choices) == set(TAGS),
            "shard",
        )
        for tag in TAGS:
            v = choices[tag]
            gpu.check(v, selected)
            need(
                value_digest(
                    dict(settings=cfg, tag=tag, choices=v, hash=value_digest(v))
                )
                == info["files"][tag],
                "choices",
            )
        hashes = {}
        for c in selected:
            k = c["id"]
            r = chunk["programs"][k]
            need(
                k not in out
                and r["case_id"] == k
                and r["settings"] == cfg
                and r["prompt_tokens"] > 0
                and 0 < r["completion_tokens"] <= 4096,
                "decoder",
            )
            need(
                all(
                    choices["fresh"][k][q]["tokens"] == choices["base"][k][q]["tokens"]
                    for q in QUERY
                ),
                "token accounting",
            )
            hashes[k] = value_digest(r)
            out[k] = dict(program=r, **{t: choices[t][k] for t in TAGS})
        need(
            value_digest(dict(settings=cfg, hashes=hashes)) == info["files"]["program"],
            "all programs",
        )
    return out


def infer(c, r):
    all_guesses = {}
    for tag in TAGS:
        val = d.infer(c, {q: r[tag][q]["logits"] for q in QUERY})
        for key, x in val.items():
            all_guesses[key if tag == "fresh" else tag + "_" + key] = x
    # Compare the first names without using the settings attached to them.
    colors = d.states(c)
    first = [
        next(w for w in line.replace(".", " ").split() if w in colors)
        for line in c["question"].splitlines()[3:5]
    ]
    all_guesses.update(
        blind=0, first=int(first[0] != first[1]), reverse=1 - all_guesses["factor4"]
    )
    return all_guesses


def decisions(c, r, physical):
    h = group_mask(c)
    guesses = infer(c, r)
    answers = {
        method: [x ^ (h if choice else 0) for x in physical]
        for method, choice in guesses.items()
    }
    writer = r["program"]["value"]
    model = writer["model"]
    need(
        legacy.prev.infer.parse(c, writer["raw"])["model"] == model, "independent parse"
    )
    m, b, kind = core.study.contract(c, model)
    if m is not None:
        need(
            corrected(c["question"], fields(m)) == (kind, fields(b)),
            "independent projection",
        )
    answers["raw"] = search(c["graph"], m)
    answers["program"] = search(c["graph"], b) if m != b else answers["raw"]
    need(set(answers) == set(METHODS), "decisions")
    return dict(
        answers=answers,
        parsed=int(model is not None),
        usable=int(m is not None),
        kind=kind,
    )


def batches():
    need(digest(LOCK) == PANEL, "panel order")
    _, gs, cs = inputs()
    preds = source(cs)
    masks = read_display(gs)
    by_name = defaultdict(list)
    for c in cs:
        by_name[c["graph"]].append(c)
    conf = version()
    for name, pair in sorted(by_name.items()):
        r = {c["id"]: preds[c["id"]] for c in pair}
        need(len(r) == len(pair) == 2, "paired")
        yield name, pair, r, masks[name], dict(
            **conf,
            graph=name,
            programs=value_digest(r),
            display=value_digest(masks[name]),
        )


def path(g):
    return ROOT / "decisions" / (g + ".json")


def reconstruct(item):
    name, pair, r, physical, cfg = item
    f = path(name)
    if not f.exists():
        v = {c["id"]: decisions(c, r[c["id"]], physical) for c in pair}
        sealed(f, dict(data=v, hash=value_digest(v), binding=cfg))
    rows = core.f.read(f, cfg)
    need(
        set(rows) == set(r)
        and all(set(row["answers"]) == set(METHODS) for row in rows.values()),
        "grid",
    )
    return name, digest(f)


def replay(workers):
    records = {}
    with ProcessPoolExecutor(workers) as pool:
        for name, h in pool.map(reconstruct, batches()):
            need(name not in records, "duplicate")
            records[name] = h
            if len(records) % 24 == 0:
                print("PAIR", len(records), flush=True)
    need(len(records) == N, "coverage")
    print(
        "FROZEN",
        sealed(
            FROZEN,
            dict(
                version=version(),
                physical=digest(PHYSICAL),
                sources=digest(gpu.SOURCES),
                records=records,
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("display", "replay", "score", "export"))
    parser.add_argument("--workers", type=int, default=6)
    o = parser.parse_args()
    need(1 <= o.workers <= 16, "parallelism")
    with worker_lock(ROOT / "stage.lock"):
        if o.action == "display":
            display(o.workers)
        elif o.action == "replay":
            replay(o.workers)
        else:
            from . import report

            {"score": report.score, "export": report.export}[o.action]()
