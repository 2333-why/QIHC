"""New solver proposals use frozen, single-decode models. Targets are absent here."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from qihc.experiment_runtime.storage import worker_lock, value_digest
from experiments.contract_feedback_v1.archive import (
    old,
    inputs,
    load,
    digest,
    save,
    require,
)
from experiments.contract_feedback_v1.projection import project
from experiments.contract_feedback_v1.run import fetch
from experiments.confirm_v1.common import SEEDS
from experiments.confirm_v1.assets import BASE
from experiments.program_control_v1.run import OUT as GEN, dest as synthetic
from experiments.public_control_v1.run import (
    OUT as PUB,
    dest as public,
    inputs as nlc,
    OLD,
)
from experiments.public_control_v1.prompt import adapt
from experiments.program_control_v1.policy import run_policy
from .kernel import rerun
from .polarity import variants

OUT = BASE / "results/E005-1.61-62_blocks"
LOCKS = (
    "f0845b89cdd1534d743a1ec22ac48977b9343f2bf2b501f746f3b19e1c637738",
    "cf3ceebdb83871cc7d693e03921f143f9639d13b434db4000f11e94bfcf0f0b4",
)


def version():
    return value_digest(
        [
            *LOCKS,
            *[
                digest(Path(__file__).with_name(f + ".py"))
                for f in ("run", "polarity", "kernel")
            ],
        ]
    )


def dest(c):
    return OUT / "choices" / (c["id"] + ".json")


def parent(c):
    return (public if c["dataset"] == "nlco" else synthetic)(c)


def decide(item):
    c, hh, h, b = item
    cid = c["id"]
    p = dest(c)
    if p.exists():
        require(load(p)["version"] == b, "revision")
        return digest(p)
    path = parent(c)
    require(digest(path) == hh, "parent")
    raw = load(path)["out"]
    ispublic = c["dataset"] == "nlco"
    if ispublic:
        a = OLD / "pred/fresh/nlco" / (cid + ".json")
        require(digest(a) == h, "historical")
        m = load(a)["model"]
    else:
        m = fetch("fresh", c, h)["model"]
    z, kind = (adapt if ispublic else project)(c["question"], m)
    opt = variants(c["question"], m) if ispublic else None
    out = defaultdict(list)
    for i, s in enumerate(SEEDS):
        x = raw["fresh_post_program"][i]
        for key, v in rerun(z, cid, s, x).items():
            out[key].append(v)
        if ispublic:
            a = y = x
            if opt:

                def solve(t):
                    if len(t["variables"]) < 8:
                        from experiments.sampler_transfer_v1.search import endpoints

                        return endpoints(t, "pbit", cid, s)["repaired"]
                    return run_policy(t, cid, s)["program"]

                a, y = solve(opt[0]), solve(opt[1])
            out["listed"].append(a)
            out["invert"].append(y)
            out["semantic"].append(y if opt and opt[2] else a)
    save(p, dict(version=b, polarity=opt[2] if opt else None, out=out))
    return digest(p)


def rows():
    for d, h in zip((GEN, PUB), LOCKS):
        require(digest(d / "frozen.json") == h, "bad freeze")
    return inputs() + nlc()


def replay():
    cases = rows()
    b = version()
    frozen = load(GEN / "frozen.json")["hashes"] + load(PUB / "frozen.json")["hashes"]
    hs = []
    for n in (46, 49):
        f = old(n) / "frozen.json"
        require(digest(f) == load(old(n) / "report.json")["files"], "file set")
        hs += load(f)
    hs += load(OLD / "manifest.json")["frozen"][:780]
    a = [(c, h, d["fresh"], b) for c, h, d in zip(cases, frozen, hs, strict=True)]
    result = []
    with ProcessPoolExecutor(8) as pool:
        for i, k in enumerate(pool.map(decide, a, chunksize=3), 1):
            result.append(k)
            if i % 250 == 0:
                print("processed", i, flush=True)
    f = OUT / "frozen.json"
    r = dict(version=b, hashes=result)
    if f.exists():
        require(load(f) == r, "prior decisions")
    else:
        save(f, r)
    print("done", digest(f))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "status":
        print(sum(dest(c).exists() for c in rows()), "of 2299")
    else:
        with worker_lock(OUT / "run.lock"):
            if mode == "replay":
                replay()
            elif mode == "report":
                from .score import report

                report()
            else:
                raise ValueError(mode)
