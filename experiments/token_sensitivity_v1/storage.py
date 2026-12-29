"""Read only lengths and identifiers of completed decodes after the cutoff."""

import time
from pathlib import Path
from experiments.blind_transfer_v1.common import STOP, digest, load, require, worker_lock
from experiments.blind_transfer_v1.replay import sealed
from .study import ROOT, OUT


def scan(folder, omit=()):
    rows = []
    for f in sorted((folder / "predictions").glob("*.json")):
        if f.name == "frozen.json" or f.stem in omit:
            continue
        r = load(f)
        inp = r["prompt_tokens"]
        out = r["completion_tokens"]
        require(r["case_id"] == f.stem, "case ID")
        require(type(inp) is int and type(out) is int and inp > 0 and 0 <= out <= 4096,
                "lengths")
        rows.append(dict(id=f.stem, input=inp, output=out, sha=digest(f)))
    return rows


def count(rows, n):
    require(len(rows) <= n and len({r["id"] for r in rows}) == len(rows), "coverage")
    return dict(stored=len(rows), input=sum(r["input"] for r in rows),
                output=sum(r["output"] for r in rows))


def audit(root):
    compact = root / "E005-1.95_binary"
    tail = compact / "llama-tail-v1"
    selection = tail / "selection.json"
    # Copies made by a successful join are not additional generation calls.
    imports = set(load(selection)["imported"]) if selection.is_file() else set()
    rows = {"llama": scan(compact / "llama", imports)}
    rows["llama_tail"] = [r for p in sorted(tail.glob("batch-??")) for r in scan(p)]
    main, extra = [{v["id"] for v in rows[k]} for k in ("llama", "llama_tail")]
    require(imports <= extra and len(main | extra) <= 504, "backup coverage")
    for k in ("a", "b", "c"):
        rows[k] = scan(root / "E005-1.121_binary32" / k)
    parts = [r["id"] for k in ("a", "b", "c") for r in rows[k]]
    require(len(parts) == len(set(parts)), "overlapping panels")
    summary = {k: count(v, 504 if k == "llama" else 168 if k == "llama_tail"
                        else 144) for k, v in rows.items()}
    return rows, dict(coverage=summary, overlap=len(main & extra),
                      unique_llama=len(main | extra), unique_q32=len(parts))


def run():
    require(time.time() >= STOP, "before cutoff")
    rows, result = audit(ROOT)
    dest = OUT / "stored_calls.json"
    meta = dict(rows=sealed(dest, rows), code=digest(Path(__file__)), **result)
    print("LEDGER", sealed(OUT / "stored.json", meta), result)


if __name__ == "__main__":
    with worker_lock(OUT / "storage.lock"):
        run()
