"""Freeze the named-graph search with no access to original optima or family IDs."""

from concurrent.futures import ProcessPoolExecutor
from experiments.blind_transfer_v1 import replay as old
from experiments.contract_feedback_v1.projection import displaced
from .common import (
    SEEDS,
    inputs,
    code,
    load,
    save,
    require,
    folder,
    file,
    digest,
    value_digest,
    worker_lock,
)
from .vote import project
from .infer import config


def prediction(tag, cs):
    f = folder(tag) / "frozen.json"
    r = load(f)
    require(
        r["config"] == config(tag) and set(r["hashes"]) == {c["id"] for c in cs},
        "prediction seal",
    )
    b = dict(
        parent=digest(f),
        code=code("vote", "replay"),
        solver=old.version(),
        seeds=list(SEEDS),
    )
    return r, b


def choose(cid, q, m):
    post, overlap, kind, proof = project(q, m)
    shifted = displaced(m, post, kind)
    results = {}
    out = {}
    exact = {}
    status = {}
    for k, a in (
        ("full", post),
        ("raw", m),
        ("overlap", overlap),
        ("displaced", shifted),
    ):
        fac = old.block(a)
        h = value_digest(a)
        if k in ("full", "raw"):
            trials = [old.policy(a, cid, s, k == "full") for s in SEEDS]
            sampled, local, met = map(list, zip(*trials, strict=True))
            out["local" if k == "full" else "raw_local"] = local
            if k == "full":
                out["sampled"] = sampled
                out["metropolis"] = (
                    met
                    if fac is None
                    else [old.finish(a, fac, cid, s, True) for s in SEEDS]
                )
            if fac is None:
                results[h] = sampled
        if h not in results:
            results[h] = [
                (
                    old.policy(a, cid, s, False)[0]
                    if fac is None
                    else old.finish(a, fac, cid, s, False)
                )
                for s in SEEDS
            ]
        out[k] = results[h]
        if k in ("full", "raw"):
            name = "highs" if k == "full" else "highs_raw"
            if k == "raw" and m == post:
                exact[name], status[name] = exact["highs"], status["highs"]
            else:
                exact[name], status[name] = old.highs(a)
    return dict(
        out=out,
        kind=kind,
        proof=proof,
        status=status,
        exact=exact,
        model=value_digest(post),
        overlap=value_digest(overlap),
        block=old.block(post) is not None,
    )


def one(args):
    tag, c, h, b, cfg = args
    p = file(tag, c)
    require(digest(p) == h, "prediction row")
    f = file(tag, c, "decisions")
    meta = dict(id=c["id"], parent=h, binding=b)
    if f.exists():
        require(load(f)["meta"] == meta, "resume")
    else:
        r = load(p)
        require(r["id"] == c["id"] and r["config"] == cfg, "inference binding")
        z = choose(c["id"], c["question"], r["value"]["model"])
        save(f, dict(meta=meta, **z))
    return digest(f)


def replay(tag):
    d = folder(tag, "decisions")
    with worker_lock(d / "worker.lock"):
        _, cs = inputs()
        r, b = prediction(tag, cs)
        tasks = ((tag, c, r["hashes"][c["id"]], b, r["config"]) for c in cs)
        hashes = {}
        with ProcessPoolExecutor(6) as pool:
            for i, (c, h) in enumerate(
                zip(cs, pool.map(one, tasks, chunksize=2), strict=True), 1
            ):
                hashes[c["id"]] = h
                if i % 50 == 0:
                    print(tag, i, flush=True)
        require(digest(folder(tag) / "frozen.json") == b["parent"], "source changed")
        print(
            "SEALED", tag, old.sealed(d / "frozen.json", dict(binding=b, hashes=hashes))
        )
