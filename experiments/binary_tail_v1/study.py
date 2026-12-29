"""Optional tail recovery for the original E005-1.95 24-question batches.

The GPU writes only to the auxiliary folder. CPU join requires both exclusive
locks and full coverage. Existing primary predictions always take precedence.
"""

import sys
from pathlib import Path
from experiments.binary_language_v1 import common as cfg
from experiments.binary_language_v1.frozen import generate, prediction
from experiments.binary_language_v1.infer import settings
from experiments.binary_language_v1.notation import encode, parse
from experiments.binary_language_v1.preflight import verify
from experiments.blind_transfer_v1.infer import allocate
from experiments.blind_transfer_v1.replay import sealed
from qihc.experiment_runtime.storage import load, digest, worker_lock, value_digest
from experiments.contract_feedback_v1.archive import require

TAG = "llama"
MAIN = cfg.OUT / TAG
AUX = cfg.OUT / "llama-tail-v1"
BATCH = 24


def ordered(cs, ids):
    require(
        len(ids) == len(cs) == 504 and len({r["id"] for r in cs}) == 504, "coverage"
    )
    keys = sorted(range(len(cs)), key=lambda i: (len(ids[i]), cs[i]["id"]))
    return [keys[j : j + BATCH] for j in range(0, len(cs), BATCH)]


def bind(cs, ids, key):
    ref = load(cfg.check(TAG))
    require(
        ref["tokenized"] == value_digest(ids) and ref["key"] == key,
        "original preflight",
    )
    blocks = ordered(cs, ids)
    return dict(
        settings=settings(TAG),
        code=digest(Path(__file__)),
        batches=[[cs[i]["id"] for i in b] for b in blocks],
        tail=list(range(20, 13, -1)),
    )


def part(j):
    return AUX / f"batch-{j:02d}"


def preflight():
    from transformers import AutoTokenizer

    root, cs, key = verify(TAG)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True)
    doc = bind(cs, [encode(tok, c) for c in cs], key)
    print("BOUND", sealed(AUX / "plan.json", doc), len(doc["batches"]), flush=True)


def gpu():
    import torch

    torch.manual_seed(17)
    torch.set_num_threads(1)
    card = torch.cuda.get_device_properties(0)
    require(
        "H200" in card.name
        and card.total_memory > (100 << 30)
        and torch.cuda.is_bf16_supported(),
        "gpu",
    )
    a = torch.ones(8, 8, dtype=torch.bfloat16, device="cuda")
    require(float((a @ a).mean()) == 8, "bf16")
    root, cs, key = verify(TAG)
    with worker_lock(AUX / "worker.lock"):
        net, tok, _ = allocate(cfg.LANE[TAG], root)
        ids = [encode(tok, c) for c in cs]
        plan = bind(cs, ids, key)
        require(plan == load(AUX / "plan.json"), "settings")
        blocks = ordered(cs, ids)
        for j in plan["tail"]:
            chunk = blocks[j]
            if all(prediction(MAIN, cs[i]).is_file() for i in chunk):
                print("Primary covers batch", j, flush=True)
                continue
            print("TAIL", j, card.name, flush=True)
            generate(
                part(j),
                plan["settings"],
                [cs[i] for i in chunk],
                [ids[i] for i in chunk],
                net,
                tok,
                parse,
                BATCH,
                card.name,
            )
        print("TAIL FINISHED", flush=True)


def coverage(plan):
    main = tail = both = 0
    missing = []
    for j, b in enumerate(plan["batches"]):
        m = all(prediction(MAIN, {"id": i}).is_file() for i in b)
        t = (part(j) / "predictions/frozen.json").is_file()
        main += m
        tail += t
        both += m and t
        if not (m or t):
            missing.append(j)
    return dict(main=main, tail=tail, overlap=both, missing=missing)


def choose(plan, primary, backup):
    """Plan first. No file is written before the whole input is valid."""
    result = {}
    for chunk in plan["batches"]:
        for key in chunk:
            src = primary.get(key, backup.get(key))
            require(src is not None, "missing: " + key)
            v = load(src)
            require(
                v["case_id"] == key and v["settings"] == plan["settings"], "settings"
            )
            require(
                v["batch_size"] == BATCH and "H200" in v["device"], "batch identity"
            )
            result[key] = src
    return result


def join():
    with (
        worker_lock(AUX / "worker.lock"),
        worker_lock(MAIN / "predictions/worker.lock"),
    ):
        f = MAIN / "predictions/frozen.json"
        plan = load(AUX / "plan.json")
        require(
            plan["settings"] == settings(TAG)
            and plan["code"] == digest(Path(__file__)),
            "code",
        )
        _, cases, _ = verify(TAG)
        require(
            sorted(c["id"] for c in cases)
            == sorted(i for b in plan["batches"] for i in b),
            "case ids",
        )
        stat = coverage(plan)
        require(not stat["missing"], "incomplete batch coverage")
        primary = {}
        backup = {}
        for j, b in enumerate(plan["batches"]):
            freeze = part(j) / "predictions/frozen.json"
            ref = None
            if freeze.exists():
                ref = load(freeze)
                require(
                    j in plan["tail"]
                    and set(b) == set(ref["hashes"])
                    and ref["settings"] == plan["settings"],
                    "tail binding",
                )
            for i in b:
                p = prediction(MAIN, dict(id=i))
                if p.is_file():
                    primary[i] = p
                if ref is not None:
                    q = prediction(part(j), dict(id=i))
                    require(digest(q) == ref["hashes"][i], "tail hash")
                    backup[i] = q
        picked = choose(plan, primary, backup)
        if f.exists():
            require(len(primary) == 504, "frozen but incomplete")
            check = load(f)
            require(
                check["settings"] == plan["settings"]
                and check["hashes"] == {k: digest(p) for k, p in primary.items()},
                "frozen",
            )
            print("Already complete", digest(f))
            return
        # Freeze the selection before importing any missing inputs. A resumed
        # join reuses exactly this selection, including the overlap audit.
        meta = AUX / "selection.json"
        if meta.exists():
            selection = load(meta)
            require(
                selection["hashes"] == {k: digest(p) for k, p in picked.items()},
                "resume",
            )
        else:
            duplicates = sorted(primary.keys() & backup.keys())
            selection = dict(
                coverage=stat,
                plan=digest(AUX / "plan.json"),
                hashes={k: digest(p) for k, p in picked.items()},
                imported=sorted(backup.keys() - primary.keys()),
                duplicates=duplicates,
                different=sum(
                    load(primary[i])["value"] != load(backup[i])["value"]
                    for i in duplicates
                ),
            )
            sealed(meta, selection)
        hashes = {}
        for c in cases:
            k = c["id"]
            dest = prediction(MAIN, c)
            if not dest.exists():
                require(k in selection["imported"], "unknown missing case")
                sealed(dest, load(picked[k]))
            hashes[k] = digest(dest)
            require(hashes[k] == selection["hashes"][k], "import")
        print(
            "JOINED",
            len(selection["imported"]),
            len(selection["duplicates"]),
            selection["different"],
            sealed(f, dict(settings=plan["settings"], hashes=hashes)),
            flush=True,
        )


if __name__ == "__main__":
    {
        "gpu": gpu,
        "preflight": preflight,
        "join": join,
        "status": lambda: print(coverage(load(AUX / "plan.json"))),
    }[sys.argv[1]]()
