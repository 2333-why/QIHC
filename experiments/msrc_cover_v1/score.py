"""Compute reference optima only after the complete per-graph output list is locked."""

import warnings
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from experiments.paper_v1.score import paired
from experiments.feedback_routing_v1.score import holm
from .run import OUT, SEEDS, SHA, cases, digest, dest, version, load, save, require

PRIMARY = ("sampled", "greedy", "coin", "single")


def check():
    f = OUT / "frozen.json"
    data = load(f)
    cs = cases()
    require(data["code"] == version(), "version")
    for c, h in zip(cs, data["hashes"], strict=True):
        require(digest(dest(c)) == h, "frozen solution")
    return cs


def stats(c, x):
    require(len(x) == c["n"] and all(v in (0, 1) for v in x), "domain")
    return (sum(x[i] + x[j] == 0 for i, j in c["edges"]), sum(x))


def target(c):
    return OUT / "reference" / (c["id"] + ".json")


def valid(c, t):
    require(t["id"] == c["id"] and t["source"] == SHA, "graph")
    require(t["status"] == 0 and abs(t["bound"] - t["objective"]) < 1e-5, "proof")
    require(stats(c, t["x"]) == (0, t["objective"]), "reference feasibility")


def exact(c):
    p = target(c)
    if not p.exists():
        n = c["n"]
        a = np.zeros((len(c["edges"]), n))
        for r, (i, j) in enumerate(c["edges"]):
            a[r, [i, j]] = 1
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options.*", category=RuntimeWarning
            )
            res = milp(
                np.ones(n),
                integrality=np.ones(n),
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(a, 1, np.inf),
                options=dict(mip_rel_gap=0.0, threads=1),
            )
        require(res.status == 0 and res.x is not None, "reference solver")
        x = np.rint(res.x).astype(int).tolist()
        require(abs(sum(x) - res.fun) < 1e-5, "primal objective")
        r = dict(
            id=c["id"],
            source=SHA,
            status=int(res.status),
            x=x,
            objective=sum(x),
            bound=float(res.mip_dual_bound),
        )
        valid(c, r)
        save(p, r)
    valid(c, load(p))
    return digest(p)


def solve():
    cs = check()
    hashes = []
    with ProcessPoolExecutor(8) as pool:
        for i, h in enumerate(pool.map(exact, cs, chunksize=2), 1):
            hashes.append(h)
            if i % 100 == 0:
                print("certified", i, flush=True)
    p = OUT / "proofs.json"
    data = dict(source=SHA, hashes=hashes)
    if p.exists():
        require(load(p) == data, "old proofs")
    else:
        save(p, data)
    print("proven", len(hashes), digest(p))


def report():
    cs = check()
    proof = load(OUT / "proofs.json")
    require(proof["source"] == SHA, "source")
    rows = defaultdict(list)
    slots = []
    strict = tied = 0
    totals = []
    for c, h in zip(cs, proof["hashes"], strict=True):
        p = target(c)
        require(digest(p) == h, "proof hash")
        ref = load(p)
        valid(c, ref)
        opt = ref["objective"]
        totals.append(opt)
        z = load(dest(c))
        require(z["id"] == c["id"], "case id")
        slots.extend(z["slots"])
        for k, arr in z["out"].items():
            vals = []
            for x in arr:
                v, f = stats(c, x)
                require(v > 0 or f >= opt, "invalid optimum")
                vals.append(
                    [int(v == 0 and f == opt), int(v == 0), opt / f if v == 0 else 0]
                )
            rows[k].append(vals)
        for x, y in zip(z["out"]["gibbs"], z["out"]["sampled"], strict=True):
            u = stats(c, x)
            v = stats(c, y)
            require(u <= v, "readout")
            strict += int(u < v)
            tied += int(u == v)
    scores = {}
    contrasts = {}
    arrays = {k: np.array(arr, float) for k, arr in rows.items()}
    n = len(cs)
    for k, a in arrays.items():
        require(a.shape == (n, 3, 3), "shape")
        scores[k] = dict(
            optimal=int(a[:, :, 0].sum()),
            feasible=int(a[:, :, 1].sum()),
            quality=float(a[:, :, 2].mean()),
            by_seed=a[:, :, 0].sum(0).astype(int).tolist(),
        )
        if k == "gibbs":
            continue
        d = arrays["gibbs"] - a
        contrasts[k] = dict(
            paired(cs, d[:, :, 2].mean(1)),
            hit_delta=paired(cs, d[:, :, 0].mean(1)),
            wins=int((d[:, :, 2] > 0).sum()),
            losses=int((d[:, :, 2] < 0).sum()),
        )
    holm([contrasts[k] for k in PRIMARY])
    run = dict(
        source=SHA,
        code=version(),
        freeze=digest(OUT / "frozen.json"),
        proofs=digest(OUT / "proofs.json"),
        seeds=list(SEEDS),
        n=n,
        runs=len(slots),
        mean_single_steps=float(np.mean(slots)),
        mean_sites=float(np.mean(slots) / 37),
        mean_cover=float(np.mean(totals)),
        mean_vertices=sum(c["n"] for c in cs) / n,
        mean_edges=sum(len(c["edges"]) for c in cs) / n,
        strict=strict,
        tied=tied,
        primary=list(PRIMARY),
        scores=scores,
        contrasts=contrasts,
    )
    p = OUT / "report.json"
    if p.exists():
        require(load(p) == run, "old score")
    else:
        save(p, run)
    print("complete", digest(p))
    print(scores)
