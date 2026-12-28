"""Hold the readout fixed. Change only the next state. No reference data in replay."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import violations, objective
from qihc.generic.factor_search import objective_scale
from experiments.conditional_archive_v1.readout import (
    corners,
    independent,
    finish,
    after,
)
from experiments.conditional_archive_v1.run import (
    BASE,
    OUT as PREV,
    dest as previous,
    require,
    load,
    save,
    worker_lock,
    digest,
    value_digest,
    models,
    bindings,
    factors,
    rows,
)
from experiments.full_policy_v1.run import policy

PIN = "e29c4ad01e8e3b2ca0c32eaf8be3da455d3d33185520b3b292ed386b30ba1ac6"
SEEDS = (103, 137, 191)
OUT = BASE / "results/E005-1.65_dynamics"


def version():
    return value_digest([PIN, digest(Path(__file__)), list(SEEDS)])


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def alternative(m, fac, cid, s, mode):
    """Each chain keeps the conditionally optimal completion as the readout."""
    n = len(m["variables"])
    rng = np.random.default_rng(seed(cid, s, "search"))
    mr = np.random.default_rng(seed(cid, s, "free162"))
    scale = objective_scale(m)
    states = rng.integers(0, 2, (16, n))
    record = states
    rank = None
    for used in range(16, 1793, 48):
        v = violations(m, record).sum(1)
        f = fac[-1] * objective(m, record) / scale
        j = int(np.lexsort((np.arange(16), f, v))[0])
        if rank is None or (v[j], f[j]) < rank:
            rank = (v[j], f[j])
            incumbent = record[j].tolist()
        if used == 1792:
            return incumbent
        free = independent(fac[1], mr.permutation(n))
        field, dv, dc = corners(m, fac, states, free, scale)
        u = rng.random(field.shape)
        best = (dv < 0) | ((dv == 0) & (dc < 0))
        tied = (dv == 0) & (dc == 0)
        if mode == "coin":
            proposal = u < 0.5
        elif mode == "greedy":
            proposal = np.where(tied, states[:, free], best)
        elif mode == "gibbs":
            t = min(0.02, 1 / (4 * scale)) ** (used / 2048)
            proposal = u < 1 / (1 + np.exp(np.clip(field / t, -700, 700)))
        else:
            raise ValueError(mode)
        states[:, free] = proposal
        record = states.copy()
        record[:, free] = np.where(tied, proposal, best)


def one(job):
    c, hashes, parent_hash, code = job
    p = dest(c)
    require(digest(previous(c)) == parent_hash, "parent case")
    if p.exists():
        require(load(p)["code"] == code, "version")
        return digest(p)
    m = models(c, hashes)["fresh_post"]
    cid = c["id"]
    fac = None
    if (
        m
        and len(m["variables"]) >= 8
        and not m["logic"]
        and all((v["lower"], v["upper"]) == (0, 1) for v in m["variables"])
    ):
        f = factors(m)
        if not np.all(f[1] | np.eye(len(m["variables"]), dtype=bool)):
            fac = f
    out = {k: [] for k in ("gibbs", "greedy", "coin", "metro")}
    for s in SEEDS:
        if fac is None:
            y = policy(m, cid, s, False)[0]
            # The intervention is on free blocks. Keep the common fallback.
            for xs in out.values():
                xs.append(y)
            continue
        out["gibbs"].append(finish(m, fac, cid, s, False))
        out["metro"].append(finish(m, fac, cid, s, True))
        for k in ("coin", "greedy"):
            x = alternative(m, fac, cid, s, k)
            out[k].append(after(m, fac, cid, s, x, False)["program"])
    save(p, dict(code=code, block=fac is not None, out=out))
    return digest(p)


def replay():
    f = PREV / "frozen.json"
    require(digest(f) == PIN, "parent")
    b = version()
    args = [
        (c, z, h, b)
        for c, z, h in zip(rows(), bindings(), load(f)["hashes"], strict=True)
    ]
    hashes = []
    with ProcessPoolExecutor(8) as pool:
        for i, h in enumerate(pool.map(one, args, chunksize=3), 1):
            hashes.append(h)
            if i % 300 == 0:
                print("progress", i, flush=True)
    p = OUT / "frozen.json"
    v = dict(code=b, hashes=hashes)
    if p.exists():
        require(load(p) == v, "old freeze")
    else:
        save(p, v)
    print("done", digest(p))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        print(sum(dest(c).exists() for c in rows()), "of 2299")
    else:
        with worker_lock(OUT / "run.lock"):
            if cmd == "replay":
                replay()
            elif cmd == "report":
                from .score import report

                report()
            else:
                raise ValueError(cmd)
