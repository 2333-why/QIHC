"""Final controls. Same input hashes, identical evaluation budgets, isolated predictions."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np
import sys, hashlib
from qihc.experiment_runtime.storage import worker_lock, value_digest
from qihc.experiment_runtime.pbit_control import seed
from experiments.confirm_v1.assets import BASE
from experiments.confirm_v1.common import SEEDS
from experiments.contract_feedback_v1.archive import load, save, digest, require, old
from experiments.contract_feedback_v1.run import fetch
from experiments.contract_feedback_v1.projection import project
from experiments.public_control_v1.run import OLD, LOCKS
from experiments.public_control_v1.prompt import adapt
from experiments.feedback_blocks_v1.run import rows, dest as prev, OUT as PREV
from experiments.feedback_blocks_v1.polarity import variants
from experiments.feedback_blocks_v1.kernel import heat, factors, after
from experiments.sampler_transfer_v1.search import polish, endpoints
from .controls import highs, metropolis

OUT = BASE / "results/E005-1.63_full"
PIN = "bd7a258d3adc78cb295ee16a0801a2a7e1f33e2066f538cdea8be659114a8299"


def version():
    p = Path(__file__)
    return value_digest([PIN, digest(p), digest(p.with_name("controls.py"))])


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def policy(m, cid, s, compare):
    if not m:
        return None, None, None
    if (
        len(m["variables"]) < 8
        or m["logic"]
        or any((v["lower"], v["upper"]) != (0, 1) for v in m["variables"])
    ):
        x = endpoints(m, "pbit", cid, s)["repaired"]
        return x, x, x
    fac = factors(m)
    block = not bool(np.all(fac[1] | np.eye(len(m["variables"]), dtype=bool)))
    x = heat(m, fac, cid, s, False, True)
    base, count = polish(m, x, np.random.default_rng(seed(cid, s, "polish")))
    require(count == 256, "reserve")
    y = heat(m, fac, cid, s, True, True) if block else x
    prog = after(m, fac, cid, s, y, False)["program"]
    met = (
        after(m, fac, cid, s, metropolis(m, fac, cid, s, block), False)["program"]
        if compare
        else None
    )
    return prog, base, met


def models(c, hashes):
    public = c["dataset"] == "nlco"
    items = {}
    for a, h in hashes.items():
        tag = a.replace("fit_", "")
        if public:
            path = OLD / "pred" / a / "nlco" / (c["id"] + ".json")
            require(digest(path) == h, "prediction")
            m = load(path)["model"]
        else:
            m = fetch(tag, c, h)["model"]
        z, _ = (adapt if public else project)(c["question"], m)
        items[tag + "_post"] = z
        if tag in ("fresh", "sft"):
            items[tag + "_raw"] = m
        if public and tag == "fresh":
            proposal = variants(c["question"], m)
            items["support"] = proposal[int(proposal[2])] if proposal else z
    return items


def one(item):
    c, hashes, h, b = item
    p = dest(c)
    if p.exists():
        require(load(p)["version"] == b, "cache")
        return digest(p)
    require(digest(prev(c)) == h, "prior run")
    prior = load(prev(c))["out"]["both"]
    items = models(c, hashes)
    zs = defaultdict(list)
    for j, s in enumerate(SEEDS):
        memo = {}
        for k in ["fresh_post"] + [a for a in items if a != "fresh_post"]:
            m = items[k]
            key = value_digest(m)
            if key not in memo:
                memo[key] = policy(m, c["id"], s, k == "fresh_post")
            x, y, met = memo[key]
            if k == "fresh_post":
                require(x == prior[j], "non-replay " + c["id"])
                zs["metropolis"].append(met)
            zs[k].append(x)
            zs[k + "_local"].append(y)
    x, status = highs(items["fresh_post"])
    save(p, dict(out=zs, version=b, exact=x, status=status))
    return digest(p)


def bindings():
    result = []
    for n in (46, 49):
        f = old(n) / "frozen.json"
        require(digest(f) == load(old(n) / "report.json")["files"], "original")
        for r in load(f):
            result.append(
                {
                    k: r[k]
                    for k in (
                        ("fresh", "base", "sft", "equal")
                        if n == 46
                        else ("fresh", "base")
                    )
                }
            )
    acc = {k: hashlib.sha256() for k in LOCKS}
    for c in rows()[1519:]:
        h = {}
        for t, v in acc.items():
            h[t] = digest(OLD / "pred" / t / "nlco" / (c["id"] + ".json"))
            v.update(bytes.fromhex(h[t]))
        result.append(h)
    require({k: v.hexdigest() for k, v in acc.items()} == LOCKS, "public")
    return result


def replay():
    f = PREV / "frozen.json"
    require(digest(f) == PIN, "parent")
    b = version()
    args = [
        (c, r, h, b)
        for c, r, h in zip(rows(), bindings(), load(f)["hashes"], strict=True)
    ]
    results = []
    with ProcessPoolExecutor(8) as pool:
        for i, h in enumerate(pool.map(one, args, chunksize=2), 1):
            results.append(h)
            if i % 200 == 0:
                print("progress", i, flush=True)
    fp = OUT / "frozen.json"
    data = dict(version=b, hashes=results)
    if fp.exists():
        require(load(fp) == data, "prior freeze")
    else:
        save(fp, data)
    print("done", digest(fp))


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "status":
        print(sum(dest(c).exists() for c in rows()), "of 2299")
    else:
        with worker_lock(OUT / "run.lock"):
            if op == "replay":
                replay()
            elif op == "report":
                from .score import report

                report()
            else:
                raise ValueError(op)
