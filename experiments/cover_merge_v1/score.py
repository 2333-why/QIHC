"""Compare exact hit rates after fixing the candidate pools."""

from collections import defaultdict, Counter
import numpy as np
from qihc.experiment_runtime.storage import value_digest
from experiments.msrc_cover_v1.data import SHA
from experiments.msrc_cover_v1.score import target, valid, stats, paired, holm
from .run import OLD, OUT, PIN, SEEDS, digest, dest, load, save, require, version, cases

# HiGHS can certify different covers of the same size. Keep each machine's
# file hashes and additionally bind all 563 ordered IDs and exact optimum values.
OBJECTIVES = "7e7bf47e372ae6ba5d335113ff2939c764e3ca420335e380965987eb92207399"
PRIMARY = ["anchor", "select", "random_merge", "degree_best", "degree_merge"]


def check_objectives(rows):
    require(value_digest(rows) == OBJECTIVES, "ordered optimum values")


def report():
    cs = cases()
    f = OUT / "frozen.json"
    snap = load(f)
    require(snap["code"] == version(), "version")
    for c, h in zip(cs, snap["hashes"], strict=True):
        require(digest(dest(c)) == h, "decision")
    proof = OLD / "proofs.json"
    proof_hash = digest(proof)
    manifest = load(proof)
    require(manifest["source"] == SHA, "proof source")
    optimum_rows = []
    rows = defaultdict(list)
    lengths = []
    for c, h in zip(cs, manifest["hashes"], strict=True):
        p = target(c)
        require(digest(p) == h, "proof")
        r = load(p)
        valid(c, r)
        optimum_rows.append((c["id"], r["objective"]))
        out = load(dest(c))
        require(out["id"] == c["id"], "case id")
        lengths.extend(out["lengths"])
        for k, xs in out["out"].items():
            vals = []
            for x in xs:
                v, y = stats(c, x)
                require(v == 0 and y >= r["objective"], "invalid cover")
                vals.append([int(y == r["objective"]), r["objective"] / y, y])
            rows[k].append(vals)
    check_objectives(optimum_rows)
    require(digest(proof) == proof_hash, "proof list changed")
    a = {k: np.array(v, float) for k, v in rows.items()}
    require(all(x.shape == (len(cs), 3, 3) for x in a.values()), "shape")
    require(np.all(a["merged"][:, :, 2] <= a["select"][:, :, 2]), "dominance")
    counts = {}
    contrasts = {}
    for k, x in a.items():
        counts[k] = dict(
            hits=int(x[:, :, 0].sum()),
            quality=float(x[:, :, 1].mean()),
            by_seed=x[:, :, 0].sum(0).astype(int).tolist(),
            mean_size=float(x[:, :, 2].mean()),
        )
        if k == "merged":
            continue
        d = a["merged"][:, :, 0] - x[:, :, 0]
        contrasts[k] = dict(
            paired(cs, d.mean(1)), wins=int((d > 0).sum()), losses=int((d < 0).sum())
        )
    holm([contrasts[k] for k in PRIMARY])
    r = dict(
        parent=PIN,
        freeze=digest(f),
        proofs=proof_hash,
        code=version(),
        n=len(cs),
        seeds=list(SEEDS),
        candidates=dict(Counter(map(str, lengths))),
        primary=PRIMARY,
        counts=counts,
        contrasts=contrasts,
    )
    p = OUT / "report.json"
    if p.exists():
        require(load(p) == r, "old report")
    else:
        save(p, r)
    print("complete", digest(p))
    print(counts, r["candidates"])
