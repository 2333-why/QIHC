"""Reuse the pinned decoder, search and scorer for a new family of prediction files."""

from concurrent.futures import ProcessPoolExecutor
import gc, time
from experiments.blind_transfer_v1 import common as base
from experiments.blind_transfer_v1.infer import decode
from experiments.blind_transfer_v1.replay import choose, sealed, version
from experiments.blind_transfer_v1.report import score_one, overview
from .common import digest, load, save, worker_lock, value_digest, require, code


def prediction(folder, c):
    return folder / "predictions" / (c["id"] + ".json")


def decision(folder, c):
    return folder / "decisions" / (c["id"] + ".json")


def generate(folder, config, cs, ids, net, tok, parse, size, device):
    import torch

    by_id = {c["id"]: v for c, v in zip(cs, ids, strict=True)}
    require(len(by_id) == len(cs), "distinct ids")
    with worker_lock(folder / "predictions" / "worker.lock"):
        ordered = sorted(cs, key=lambda c: (len(by_id[c["id"]]), c["id"]))
        count = 0
        for c in cs:
            p = prediction(folder, c)
            if p.exists():
                r = load(p)
                require(r["settings"] == config and r["case_id"] == c["id"], "resume")
                count += 1
        batches = [ordered[i : i + size] for i in range(0, len(cs), size)]
        print("BEGIN", folder.name, len(cs), size, count, flush=True)
        while batches:
            b = batches.pop(0)
            if all(prediction(folder, c).exists() for c in b):
                continue
            if time.time() > base.STOP - 30:
                raise TimeoutError("cutoff")
            x = [by_id[c["id"]] for c in b]
            split = False
            try:
                texts, lens, seconds = decode(net, tok, x)
            except torch.cuda.OutOfMemoryError:
                if len(b) == 1:
                    raise
                split = True
            if split:
                gc.collect()
                torch.cuda.empty_cache()
                mid = len(b) // 2
                batches[:0] = [b[:mid], b[mid:]]
                print("SPLIT", len(b), flush=True)
                continue
            for c, z, raw, n in zip(b, x, texts, lens, strict=True):
                p = prediction(folder, c)
                if p.exists():
                    continue
                save(
                    p,
                    dict(
                        settings=config,
                        case_id=c["id"],
                        value=parse(c, raw),
                        prompt_tokens=len(z),
                        completion_tokens=n,
                        batch_size=len(b),
                        seconds_per_case=seconds / len(b),
                        device=device,
                    ),
                )
                count += 1
            print(
                "DONE",
                folder.name,
                count,
                len(cs),
                max(lens),
                round(seconds, 2),
                flush=True,
            )
        files = {c["id"]: digest(prediction(folder, c)) for c in cs}
        print(
            "FROZEN",
            folder.name,
            sealed(
                folder / "predictions/frozen.json", dict(settings=config, hashes=files)
            ),
        )


def manifest(folder, cfg, cs):
    f = folder / "predictions/frozen.json"
    r = load(f)
    require(
        r["settings"] == cfg and set(r["hashes"]) == {c["id"] for c in cs},
        "incomplete generation",
    )
    key = dict(
        predictions=digest(f),
        solver=version(),
        seeds=list(base.SEEDS),
        runner=code("frozen"),
    )
    return r["hashes"], key


def one(task):
    folder, c, h, cfg, key = task
    p = prediction(folder, c)
    require(digest(p) == h, "inference changed")
    f = decision(folder, c)
    if f.is_file():
        z = load(f)
        require(
            z["case"] == c["id"] and z["prediction"] == h and z["binding"] == key,
            "resume",
        )
    else:
        a = load(p)
        require(a["case_id"] == c["id"] and a["settings"] == cfg, "generation settings")
        save(
            f,
            dict(
                case=c["id"],
                prediction=h,
                binding=key,
                **choose(c, a["value"]["model"]),
            ),
        )
    return digest(f)


def replay(folder, cfg, cs):
    with worker_lock(folder / "decisions/worker.lock"):
        h, key = manifest(folder, cfg, cs)
        work = ((folder, c, h[c["id"]], cfg, key) for c in cs)
        hashes = {}
        with ProcessPoolExecutor(6) as pool:
            for i, (c, z) in enumerate(
                zip(cs, pool.map(one, work, chunksize=2), strict=True), 1
            ):
                hashes[c["id"]] = z
                if i % 100 == 0:
                    print(folder.name, i, flush=True)
        print(
            "SEALED",
            folder.name,
            sealed(folder / "decisions/frozen.json", dict(binding=key, hashes=hashes)),
        )


def report(folder, cfg, cs):
    with worker_lock(folder / "report.lock"):
        h, key = manifest(folder, cfg, cs)
        f = folder / "decisions/frozen.json"
        lock = load(f)
        require(
            lock["binding"] == key and set(lock["hashes"]) == set(h), "search coverage"
        )
        checked = []
        for c in cs:
            p, d = prediction(folder, c), decision(folder, c)
            cid = c["id"]
            require(
                digest(p) == h[cid] and digest(d) == lock["hashes"][cid], "row hashes"
            )
            pred = load(p)
            row = load(d)
            require(
                row["prediction"] == h[cid]
                and row["binding"] == key
                and pred["settings"] == cfg,
                "link",
            )
            checked.append((c, pred, row))
        refs = base.OUT / "references.json"
        require(digest(refs) == load(base.MAN)["references"], "references")
        truth = load(refs)
        rows = [score_one(c, r, z, truth[c["id"]]) for c, r, z in checked]
        stats = overview(rows)
        obj = dict(
            source=digest(f), code=base.code(["report.py"]), rows=rows, overview=stats
        )
        sha = sealed(folder / "report.json", obj)
        print("REPORTED", folder.name, sha)
        for k in base.COUNT:
            x = stats[k]
            print(
                k,
                x["valid"],
                x["raw_match"],
                x["post_match"],
                [sum(x["hits"][a]) for a in ("full", "raw", "local", "sampled")],
            )


def status(folder):
    marks = []
    for phase in ("predictions", "decisions"):
        p = folder / phase
        marks.append(
            str(len(list(p.glob("[in]*.json"))))
            + ("*" if (p / "frozen.json").exists() else "")
        )
    return [*marks, "scored" if (folder / "report.json").exists() else "-"]
