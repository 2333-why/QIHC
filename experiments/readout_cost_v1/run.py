"""Paired prefix and full search timings. No reference labels are read by the replay."""

import os
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from experiments.conditional_archive_v1.readout import prefix, after, independent
from experiments.conditional_archive_v1.run import (
    BASE,
    OUT as BEFORE,
    dest as previous,
    require,
    models,
    bindings,
    rows,
    digest,
    load,
    save,
    worker_lock,
    value_digest,
    SEEDS,
    factors,
)
from experiments.conditional_dynamics_v1.run import PIN
from experiments.feedback_blocks_v1.kernel import heat
from experiments.sampler_transfer_v1.search import polish
from experiments.contract_feedback_v1.archive import split
from qihc.generic.bounded import objective, violations
from qihc.generic.factor_search import objective_scale
from qihc.experiment_runtime.pbit_control import seed

OUT = BASE / "results/E005-1.70_cost"
ARMS = ("conditional", "sampled", "longer", "local")
EXPECTED = {"evaluation": 750, "public": 600}
FROZEN = {
    "conditional": "fresh_post",
    "sampled": "sampled",
    "local": "fresh_post_local",
}


def version():
    return value_digest([PIN, digest(Path(__file__)), list(SEEDS)])


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def eligible(m):
    if not m or m["logic"] or len(m["variables"]) < 8:
        return None
    if any((v["lower"], v["upper"]) != (0, 1) for v in m["variables"]):
        return None
    fac = factors(m)
    return None if np.all(fac[1] | np.eye(len(m["variables"]), dtype=bool)) else fac


def sample_only(m, fac, cid, s, steps):
    """Fast control skips unsigned fields, copies and tie-breaking for readout."""
    n = len(m["variables"])
    rng = np.random.default_rng(seed(cid, s, "search"))
    mr = np.random.default_rng(seed(cid, s, "free162"))
    scale = objective_scale(m)
    temp = min(0.02, 1 / (4 * scale))
    x = rng.integers(0, 2, (16, n))
    u, _, q, b, sign = fac
    best = None
    for step in range(steps + 1):
        v = violations(m, x).sum(1)
        f = sign * objective(m, x) / scale
        j = int(np.lexsort((np.arange(16), f, v))[0])
        if best is None or (v[j], f[j]) < best:
            best = (v[j], f[j])
            inc = x[j].tolist()
        if step == steps:
            return inc, x
        # Stretch the 37 transitions, matching the first and last actual temperatures.
        t = temp ** ((16 + 48 * step * 36 / (steps - 1)) / 2048)
        free = independent(fac[1], mr.permutation(n))
        z = x.copy()
        z[:, free] = 0
        h = z.copy()
        h[:, free] = 1
        v0, v1 = np.split(violations(m, np.vstack([z, h]))[:, 1:], 2)
        fields = sign * (b[free] + z @ q[:, free]) / scale + 3 * (
            (v1**2 - v0**2) @ u[:, free]
        )
        x[:, free] = rng.random(fields.shape) < 1 / (
            1 + np.exp(np.clip(fields / t, -700, 700))
        )


def run_arm(name, m, fac, cid, s):
    start = perf_counter_ns()
    if name == "conditional":
        x, chain = prefix(m, fac, cid, s)
    elif name == "local":
        x, chain = heat(m, fac, cid, s, False, True), None
    else:
        x, chain = sample_only(m, fac, cid, s, 37 if name == "sampled" else 46)
    cut = perf_counter_ns()
    if name == "local":
        y, count = polish(m, x, np.random.default_rng(seed(cid, s, "polish")))
        require(count == 256, "budget")
    else:
        y = after(m, fac, cid, s, x, False)["program"]
    end = perf_counter_ns()
    return chain, dict(pre=x, final=y, prefix_ns=cut - start, total_ns=end - start)


def one_seed(c, m, fac, s, old, idx):
    cid = c["id"]
    order = np.random.default_rng(seed(cid, s, "timing170")).permutation(len(ARMS))
    results, chains = {}, {}
    for i in order:
        k = ARMS[i]
        chains[k], results[k] = run_arm(k, m, fac, cid, s)
    require(
        np.array_equal(chains["conditional"], chains["sampled"]), "trajectory " + cid
    )
    for k, tag in FROZEN.items():
        require(results[k]["final"] == old[tag][idx], f"reproduction {cid} {k}")
    pair = [results[k]["pre"] for k in ("conditional", "sampled")]
    r = violations(m, np.asarray(pair)).sum(1)
    f = fac[-1] * objective(m, np.asarray(pair))
    a, b = list(zip(r.tolist(), f.tolist()))
    require(a <= b, "dominance " + cid)
    return dict(strict=a < b, arms=results)


def replay():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        require(os.environ.get(key) == "1", key + " must equal 1")
    frozen = BEFORE / "frozen.json"
    require(digest(frozen) == PIN, "parent decisions")
    code = version()
    counts = dict.fromkeys(EXPECTED, 0)
    index = {}
    warmed = False
    for i, (c, hashes, h) in enumerate(
        zip(rows(), bindings(), load(frozen)["hashes"], strict=True)
    ):
        group = "public" if c["dataset"] == "nlco" else split(i, c)
        if group not in counts:
            continue
        m = models(c, hashes)["fresh_post"]
        fac = eligible(m)
        if fac is None:
            continue
        require(digest(previous(c)) == h, "parent case")
        p = dest(c)
        if p.exists():
            obj = load(p)
            require((obj["code"], obj["parent"]) == (code, h), "revision")
        else:
            old = load(previous(c))["out"]
            if not warmed:
                one_seed(c, m, fac, SEEDS[0], old, 0)
                warmed = True
            trials = [one_seed(c, m, fac, s, old, j) for j, s in enumerate(SEEDS)]
            save(p, dict(code=code, parent=h, group=group, trials=trials))
        counts[group] += 1
        index[c["id"]] = digest(p)
        if len(index) % 100 == 0:
            print(len(index), counts, flush=True)
    require(counts == EXPECTED, "selection")
    v = dict(code=code, hashes=index)
    p = OUT / "frozen.json"
    if p.exists():
        require(load(p) == v, "old freeze")
    else:
        save(p, v)
    print("done", counts, digest(p))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        print(len(list((OUT / "choices").glob("*.json"))), "of", sum(EXPECTED.values()))
    else:
        with worker_lock(OUT / "run.lock"):
            if cmd == "replay":
                replay()
            elif cmd == "report":
                from .score import report

                report()
            else:
                raise ValueError(cmd)
