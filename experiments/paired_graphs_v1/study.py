"""Frozen task requests and references are separate from the selection mechanism."""

import sys, time, os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from experiments.blind_transfer_v1.infer import parse, allocate
from experiments.blind_transfer_v1.report import score_one
from experiments.binary_language_v1 import frozen
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from qihc.experiment_runtime.storage import save
from . import panel
from .panel import (
    OUT,
    LOCK,
    require,
    b,
    replay,
    digest,
    load,
    value_digest,
    worker_lock,
    preflight,
    timing,
)


def config():
    return dict(inputs=digest(LOCK), adapter=panel.ADAPTER, batch=16)


def gpu(end):
    import torch

    require(
        end > time.time() + 30 and os.environ["HF_HUB_OFFLINE"] == "1", "offline window"
    )
    b.STOP = end
    with worker_lock(OUT / "gpu.lock"):
        plan, cs = panel.inputs()
        if (OUT / "predictions/frozen.json").is_file():
            frozen.manifest(OUT, config(), cs)
            return
        root, adapter = panel.model()
        torch.set_num_threads(1)
        torch.manual_seed(17)
        dev = torch.cuda.get_device_properties(0)
        require(
            "H200" in dev.name
            and dev.total_memory / 2**30 > 100
            and torch.cuda.is_bf16_supported(),
            "device",
        )
        a = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
        require(float((a @ a).mean()) == 8, "BF16")
        print(
            "DEVICE",
            dev.name,
            round(dev.total_memory / 2**30, 1),
            torch.__version__,
            flush=True,
        )
        net, tok, engine = allocate(71, root)
        engine.restore(torch.load(adapter, map_location="cpu", weights_only=True))
        net.eval()
        net.gradient_checkpointing_disable()
        ids = [preflight.encode(tok, c) for c in cs]
        require(value_digest(ids) == plan["encoded"], "tokenized inputs")
        frozen.generate(OUT, config(), cs, ids, net, tok, parse, 16, dev.name)


def stored(c):
    return OUT / "traces" / (c["id"] + ".json")


def solve_one(job):
    c, h, key = job
    p = frozen.prediction(OUT, c)
    require(digest(p) == h, "prediction hash")
    pred = load(p)
    require(pred["settings"] == config() and pred["case_id"] == c["id"], "inference")
    f = stored(c)
    bind = dict(prediction=h, solver=key, case=c["id"])
    if f.exists():
        x = load(f)
        require(
            x["binding"] == bind and value_digest(x["content"]) == x["hash"], "resume"
        )
        return digest(f)
    m = pred["value"]["model"]
    # Couple the random streams of all requests by graph, never by task or its answer.
    view = dict(id=c["graph"], question=c["question"])
    z = replay.choose(view, m)
    z.pop("seconds")
    z["case"] = c["id"]
    trace = timing.capture(dict(c, id=c["graph"]), m, z)
    data = dict(decision=z, trace=trace)
    save(f, dict(binding=bind, content=data, hash=value_digest(data)))
    return digest(f)


def run():
    with worker_lock(OUT / "run.lock"):
        _, cs = panel.inputs()
        files, key = frozen.manifest(OUT, config(), cs)
        hashes = {}
        with ProcessPoolExecutor(3) as pool:
            tasks = [(c, files[c["id"]], key) for c in cs]
            for i, (c, h) in enumerate(
                zip(cs, pool.map(solve_one, tasks, chunksize=2), strict=True), 1
            ):
                hashes[c["id"]] = h
                if i % 48 == 0:
                    print("REPLAY", i, flush=True)
        print(
            "SEALED",
            replay.sealed(OUT / "traces/frozen.json", dict(key=key, hashes=hashes)),
        )


def mark(job):
    c, ref, h, expected = job
    f = stored(c)
    require(digest(f) == h, "trajectory changed")
    row = load(f)
    require(
        row["binding"]["prediction"] == expected == digest(frozen.prediction(OUT, c)),
        "link",
    )
    a = row["content"]
    original = score_one(c, load(frozen.prediction(OUT, c)), a["decision"], ref)
    pools = a["trace"]["pools"]
    out = {}
    for arm, choices in a["trace"]["choices"].items():
        y = {
            k: [] for k in ("online", "draft", "corrected", "oracle", "size", "unique")
        }
        require(len(choices) == len(b.SEEDS), "search seeds")
        for j, z in enumerate(choices):
            if z is None:
                obs = {k: 0 for k in y}
            else:
                obs = timing.outcomes(
                    ref,
                    timing.unpack(pools[z["pool"]]),
                    {k: z[k] for k in timing.SELECTORS},
                )
            require(obs["online"] == original["hits"][arm][j], "scored endpoint")
            for k in y:
                y[k].append(obs[k])
        out[arm] = y
    return dict(**original, graph=c["graph"], arms=out, optimum=ref["optimum"])


def contrast(r):
    def get(k, x):
        return np.asarray(r["arms"][k][x])

    h, c = get("full", "online"), get("full", "oracle")
    m = c - h
    dr, dl = get("raw", "oracle"), get("local", "oracle")
    hr, hl = get("raw", "online"), get("local", "online")
    return dict(
        feedback=(dr - hr - m) - (c - dr),
        guidance=(c - dl) - (dl - hl - m),
        upper=h - dl,
        late=h - get("raw", "corrected"),
    )


def aggregate(rows, groups):
    require(len(rows) == 4 * len(groups) and len(groups) == len(set(groups)), "sample")
    diffs = {}
    bounds = []
    for g in groups:
        subset = [v for v in rows if v["graph"] == g]
        require(
            Counter(r["family"] for r in subset) == Counter(panel.FAMILIES), "tasks"
        )
        sets = [r for r in subset if r["family"] != "MAXCUT"]
        cap = max(Counter(int(r["optimum"]) for r in sets).values())
        correct = sum(sum(r["hits"]["full"]) for r in sets)
        bounds.append(dict(graph=g, ceiling=cap * 3, actual=correct))
        scores = [contrast(r) for r in subset]
        for k in scores[0]:
            z = np.asarray([v[k] for v in scores])
            require(z.shape == (4, 3), "seed count")
            diffs.setdefault(k, []).append(int(z.sum()))
    group = [dict(id=g) for g in groups]
    tests = {
        k: dict(total=sum(v), **paired(group, np.array(v) / 12))
        for k, v in diffs.items()
    }
    require(len(tests) == 4, "multiplicity")
    holm(list(tests.values()))
    return tests, bounds


def totals(rows):
    def summ(k):
        return {
            a: sum(sum(r["arms"][k][a]) for r in rows)
            for a in ("online", "draft", "corrected", "oracle")
        }

    return dict(
        n=len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in ("valid", "raw_match", "post_match", "prompt", "tokens")
        },
        arms={k: summ(k) for k in timing.ARMS},
        highs=sum(r["hits"]["highs"][0] for r in rows),
        highs_raw=sum(r["hits"]["highs_raw"][0] for r in rows),
        feasible=sum(sum(r["feasible"]["full"]) for r in rows),
        sampled=sum(sum(r["hits"]["sampled"]) for r in rows),
    )


def report():
    with worker_lock(OUT / "report.lock"):
        plan, cs = panel.inputs()
        files, key = frozen.manifest(OUT, config(), cs)
        f = OUT / "traces/frozen.json"
        z = load(f)
        require(key == z["key"] and set(z["hashes"]) == set(files), "incomplete replay")
        for c in cs:
            i = c["id"]
            require(
                digest(frozen.prediction(OUT, c)) == files[i]
                and digest(stored(c)) == z["hashes"][i],
                "changed row",
            )
        r = OUT / "references.json"
        require(digest(r) == plan["refs"], "references")
        refs = load(r)
        with ProcessPoolExecutor(3) as pool:
            rows = list(
                pool.map(
                    mark,
                    [
                        (c, refs[c["id"]], z["hashes"][c["id"]], files[c["id"]])
                        for c in cs
                    ],
                    chunksize=3,
                )
            )
        graphs = panel.check(cs)
        tests, bounds = aggregate(rows, graphs)
        body = dict(
            manifest=digest(LOCK),
            predictions=key["predictions"],
            traces=digest(f),
            rows=replay.sealed(OUT / "rows.json", rows),
            groups=len(graphs),
            tests=tests,
            overall=totals(rows),
            by_task={
                t: totals([r for r in rows if r["family"] == t]) for t in panel.FAMILIES
            },
            membership=dict(
                ceiling=sum(v["ceiling"] for v in bounds),
                actual=sum(v["actual"] for v in bounds),
                n=9 * len(bounds),
            ),
        )
        print(
            "SCORED",
            replay.sealed(OUT / "report.json", body),
            body["rows"],
            body["membership"],
        )
        for k, v in tests.items():
            print(k, v["delta"], v["holm"])
        print(body["overall"])


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "gpu":
        gpu(int(args[0]))
    elif command == "status":
        print(
            "pred",
            len(list((OUT / "predictions").glob("n*.json"))),
            (OUT / "predictions/frozen.json").exists(),
            "trace",
            len(list((OUT / "traces").glob("n*.json"))),
            (OUT / "traces/frozen.json").exists(),
            "scored",
            (OUT / "report.json").exists(),
        )
    elif command == "replay":
        run()
    elif command == "score":
        report()
    else:
        raise ValueError(command)
