"""Public replication, with version-locked inputs and subsequent scoring."""

import hashlib, sys, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from qihc.experiment_runtime.storage import worker_lock, value_digest
from experiments.confirm_v1.assets import BASE
from experiments.confirm_v1.common import SEEDS
from experiments.contract_feedback_v1.archive import load, save, digest, require
from experiments.program_control_v1.run import factorial
from experiments.program_control_v1.policy import endpoints
from .prompt import adapt

OLD = BASE / "results/E005-1.28-30_paper"
REF = BASE / "results/E005-1.23_sampler_transfer"
OUT = BASE / "results/E005-1.60_public"
SOURCE = "321cffff5aa7afa59b5f220cd61afb58c2f79dea58cf7e64f655328df5cb6ac1"
LABEL = "b789080f9648537d8652a6c88873cfaff9ff1851cf737531289d7b672002c873"
LOCKS = {
    "base": "52af1d8b5b0b46efc75516f396f1a726e5eccd7cf186cb6cdb9f994509456cb0",
    "sft": "4ce11464a2621fc364987bbe6e943302edecdd4680da940392631087307fb6ff",
    "fresh": "a0b76208b810bbbb2657c959563bf7c4d4eaa7bfc0ccaf840adfb9afb86b5adf",
    "fit_equal": "579d1da25cd57d21e704bf4e95a7ac2558fd23e04f1ed1940b91a70b4fa9ad5a",
}


def version():
    p = Path(__file__)
    return value_digest([SOURCE, LABEL, digest(p), digest(p.with_name("prompt.py"))])


def dest(c):
    return OUT / "decisions" / (c["id"] + ".json")


def inputs():
    require(
        digest(OLD / "manifest.json") == SOURCE
        and digest(OLD / "cases.json")
        == "4440ccb8eab6e87ef44417834c871c5b3b114b6e3a45f420c2d5c96d5acb9a79",
        "inputs",
    )
    cases = [c for c in load(OLD / "cases.json") if c["dataset"] == "nlco"]
    require(len(cases) == 780, "count")
    return cases


def worker(args):
    c, hashes, b = args
    p = dest(c)
    if p.exists():
        require(load(p)["version"] == b, "version")
        return digest(p)
    cid = c["id"]
    models = {}
    kinds = {}
    for tag, h in hashes.items():
        t = tag.replace("fit_", "")
        raw = (OLD / "pred" / tag / "nlco" / (cid + ".json")).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == h, "pred changed")
        m = json.loads(raw)["model"]
        y, k = adapt(c["question"], m)
        kinds[t] = k
        models[t] = (m, y)
    if len(c["variable_names"]) < 8:
        z = {}
        for tag, (m, y) in models.items():
            for kind, model in (("raw", m), ("post", y)):
                xs = [
                    endpoints(model, "pbit", cid, s)["repaired"] if model else None
                    for s in SEEDS
                ]
                for opt in ("program", "fixed"):
                    z[tag + "_" + kind + "_" + opt] = xs
                if tag == "fresh" and kind == "post":
                    for arm in ("memory", "random_mask", "uniform_program"):
                        z["fresh_post_" + arm] = xs
                    pt = [
                        endpoints(y, "pt", cid, s)["repaired"] if y else None
                        for s in SEEDS
                    ]
                    z["fresh_post_pt"] = z["fresh_post_pt_program"] = pt
    else:
        z = factorial(cid, models)
    save(p, dict(version=b, kinds=kinds, out=z))
    return digest(p)


def replay():
    rows = inputs()
    lock = load(OLD / "manifest.json")
    allhashes = []
    totals = {k: hashlib.sha256() for k in LOCKS}
    for i, c in enumerate(rows):
        fs = {}
        for tag in LOCKS:
            h = digest(OLD / "pred" / tag / "nlco" / (c["id"] + ".json"))
            if tag == "fresh":
                require(h == lock["frozen"][i][tag], "archived model")
            totals[tag].update(bytes.fromhex(h))
            fs[tag] = h
        allhashes.append(fs)
    require({k: v.hexdigest() for k, v in totals.items()} == LOCKS, "prediction set")
    b = version()
    hs = []
    with ProcessPoolExecutor(8) as pool:
        for i, h in enumerate(
            pool.map(
                worker,
                [(c, f, b) for c, f in zip(rows, allhashes, strict=True)],
                chunksize=2,
            ),
            1,
        ):
            hs.append(h)
            if i % 100 == 0:
                print("progress", i, flush=True)
    f = OUT / "frozen.json"
    v = dict(version=b, hashes=hs)
    if f.exists():
        require(load(f) == v, "previous freeze")
    else:
        save(f, v)
    print("frozen", digest(f))


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "status":
        print(sum(dest(c).exists() for c in inputs()), "of 780")
    else:
        with worker_lock(OUT / "run.lock"):
            if op == "replay":
                replay()
            elif op == "report":
                from .score import report

                report()
            else:
                raise ValueError(op)
