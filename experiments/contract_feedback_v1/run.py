"""Run CPU interventions on frozen predictions. Freeze all choices before scoring."""

import argparse
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from qihc.experiment_runtime.storage import value_digest, worker_lock
from experiments.confirm_v1.common import SEEDS
from experiments.confirm_v1.infer import path, endpoints
from experiments.local_probes_v1 import control
from .archive import (
    TARGET,
    BIND,
    load,
    save,
    digest,
    inputs,
    old,
    audit,
    require,
    split,
)
from .projection import project, displaced, witness
from .moves import finish

POLICIES = ("real", "local", "rule", "blind", "swapped", "random")
SOLVERS = (
    "compile",
    "project",
    "wrong",
    "plain_fixed",
    "project_fixed",
    "old",
    "old_rule",
    "old_local",
)
ARMS = (
    SOLVERS
    + tuple(prefix + "_" + k for prefix in ("memo", "joint") for k in POLICIES)
    + ("late", "witness")
)


def binding():
    files = {
        x.name: digest(x)
        for x in Path(__file__).parent.glob("*.py")
        if x.name in ("run.py", "projection.py", "moves.py", "archive.py")
    }
    return value_digest([BIND, dict(sorted(files.items()))])


def location(c):
    return TARGET / "decisions" / (c["id"] + ".json")


def fetch(k, c, h):
    p = path(k, c)
    require(digest(p) == h, "changed file")
    r = load(p)
    require(r["manifest"] == BIND, "changed input")
    return r["value"]


def intervene(item):
    c, files, b = item
    dest = location(c)
    if dest.exists():
        require(load(dest)["version"] == b, "wrong version")
        return digest(dest)
    cid = c["id"]
    m = fetch("compile", c, files["compile"])["model"]
    routes = fetch("route", c, files["route"])["out"]
    y, kind = project(c["question"], m)
    wrong = displaced(m, y, kind)
    out = defaultdict(list)
    meta = []
    for s, r in zip(SEEDS, routes, strict=True):
        if not m:
            require(r is None, "unavailable case")
            for a in ARMS:
                out[a].append(None)
            meta.append(dict(witness=False, fill=0, action=None))
            continue
        require(r is not None and "decision" in r, cid)
        memo = {}

        def solve(t, method):
            key = (value_digest(t), method)
            if key not in memo:
                memo[key] = endpoints(t, method, cid, s)
            return memo[key]

        pt = solve(m, "pt")
        modified = solve(y, "pt")
        pb = solve(m, "pbit")
        require(pb["repaired"] == r["fixed"], "pbit divergence " + cid)
        p = control.trial(m, pb["prefix"], cid, s)
        require(p == r["pilot"], "probe divergence " + cid)
        for a, x in dict(
            compile=pt["repaired"],
            project=modified["repaired"],
            wrong=solve(wrong, "pt")["repaired"],
            plain_fixed=r["fixed"],
            project_fixed=solve(y, "pbit")["repaired"],
            old=r["real"],
            old_rule=r["rule"],
            old_local=r["local"],
        ).items():
            out[a].append(x)
        actions = dict(r["decision"]["actions"], local=0)
        shared = {}

        def end(t, action, memory):
            key = (value_digest(t), action, memory)
            if key not in shared:
                shared[key] = finish(t, p["start"], cid, s, action, memory)
            return shared[key]

        op = actions["real"]
        require(end(m, op, False)[0] == r["real"], "suffix divergence " + cid)
        for k in POLICIES:
            out["memo_" + k].append(end(m, actions[k], True)[0])
            out["joint_" + k].append(end(y, actions[k], True)[0])
        out["late"].append(end(y, op, False)[0])
        use = witness(p["start"], m, y, kind)
        out["witness"].append(out["joint_real" if use else "memo_real"][-1])
        meta.append(dict(witness=use, fill=end(y, op, True)[1], action=op))
    require(set(out) == set(ARMS), "arm keys")
    save(dest, dict(version=b, kind=kind, source=files, outputs=out, meta=meta))
    return digest(dest)


def replay(workers):
    rows = inputs()
    require(load(TARGET / "verified.json")["manifest"] == BIND, "run audit first")
    files = []
    for i in (48, 49):
        f = old(i) / "frozen.json"
        require(digest(f) == load(old(i) / "report.json")["files"], "source lock")
        files += load(f)
    b = binding()
    print("replay", b, len(rows), flush=True)
    hashes = []
    with ProcessPoolExecutor(workers) as pool:
        for j, h in enumerate(
            pool.map(
                intervene,
                [(c, f, b) for c, f in zip(rows, files, strict=True)],
                chunksize=2,
            ),
            1,
        ):
            hashes.append(h)
            if j % 100 == 0:
                print("cases", j, flush=True)
    freeze = TARGET / "frozen.json"
    locked = dict(version=b, hashes=hashes)
    if freeze.exists():
        require(load(freeze) == locked, "changed after freeze")
    else:
        save(freeze, locked)
    print("frozen", digest(freeze), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["audit", "replay", "report", "status"])
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.mode == "status":
        print(sum(location(c).exists() for c in inputs()), "of 1519")
        return
    with worker_lock(TARGET / "run.lock"):
        if a.mode == "audit":
            audit()
        elif a.mode == "replay":
            replay(a.workers)
        else:
            from .report import report

            report()


if __name__ == "__main__":
    main()
