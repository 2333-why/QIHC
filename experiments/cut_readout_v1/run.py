"""Archive every choice, certify direct signed cuts and freeze before analysis."""

from concurrent.futures import ProcessPoolExecutor
import sys
import time
import numpy as np
from qihc.experiment_runtime.storage import (
    worker_lock,
    save,
    digest,
    load,
    value_digest,
)
from experiments.blind_transfer_v1.replay import sealed
from experiments.contract_feedback_v1.archive import require
from .data import SEEDS, HERE, INDEX, OUT, graph
from .kernel import masks, draw, cuts, serial
from .two_color import region, solve, alternate


def root(n):
    require(n in (79, 80), "iteration")
    return OUT / "checked" / f"E005-1.{n}"


def path(n, name, s):
    return root(n) / "choices" / (name + "-" + str(s) + ".json")


def pack(x):
    return np.packbits(x).tobytes().hex()


def unpack(row, n):
    bitstring = np.unpackbits(np.frombuffer(bytes.fromhex(row["bits"]), dtype=np.uint8))
    require(
        len(bitstring) == 8 * ((n + 7) // 8) and not np.any(bitstring[n:]), "bit length"
    )
    return bitstring[:n].astype(np.int64)


def serialize(row):
    v, x, j = row
    return dict(value=int(v), bits=pack(x), step=int(j))


def direct(a, case):
    x = unpack(case, a.shape[0])
    arcs = a.tocoo()
    q = arcs.row < arcs.col
    true = int(arcs.data[q] @ (x[arcs.row[q]] ^ x[arcs.col[q]]))
    require(case["value"] == true, "direct signed cut")
    return true


def binding(n):
    source = {
        f: digest(HERE / f)
        for f in ("kernel.py", "data.py", "run.py", "gset.json", "two_color.py")
    }
    info = dict(experiment=n, source=source, seeds=list(SEEDS))
    if n == 80:
        f = root(79) / "frozen.json"
        require(load(f)["binding"] == binding(79), "parent code")
        info["parent"] = digest(f)
    return info


def choose(n, name, s, a):
    start = time.perf_counter()
    blocks = masks(a, name, s)
    elapsed = dict(masks=time.perf_counter() - start)
    data = {}
    trace = None
    total = sum(map(len, blocks))
    local = n == 80
    for mode in ["heat", "metro"] if local else ["heat", "metro", "greedy", "coin"]:
        start = time.perf_counter()
        y, x, values, _ = draw(a, name, s, blocks, mode, local)
        elapsed[mode] = time.perf_counter() - start
        data[mode] = serialize(y)
        if mode == "heat":
            data["sampled"] = serialize(x)
            trace = values
    for label, count in (
        [("matched", total)] if local else [("matched", total), ("single", 111)]
    ):
        start = time.perf_counter()
        v = serial(a, name, s, count, local)
        elapsed[label] = time.perf_counter() - start
        data[label] = serialize(v)
    region_stats = {}
    if local:
        h = path(79, name, s)
        require(
            load(root(79) / "frozen.json")["hashes"][h.name] == digest(h), "old record"
        )
        old = load(h)
        require(old["masks"] == value_digest([b.tolist() for b in blocks]), "blocks")
        data.update(legacy=old["data"]["heat"], greedy=old["data"]["greedy"])
        for lab in ("heat", "legacy", "greedy"):
            raw = data[lab]
            j = raw["step"]
            x = unpack(raw, a.shape[0])
            start = time.perf_counter()
            f, g, flip = region(a, blocks[max(j, 0)], name, s)
            elapsed[lab + "_region"] = time.perf_counter() - start
            start = time.perf_counter()
            y = solve(a, x, f, g, flip)
            elapsed[lab + "_cut"] = time.perf_counter() - start
            start = time.perf_counter()
            z, steps = alternate(a, x, f, g)
            elapsed[lab + "_alt"] = time.perf_counter() - start
            require(cuts(a, y) >= cuts(a, z) >= raw["value"], "conditional optimum")
            data[lab + "_cut"] = serialize((cuts(a, y), y, j))
            data[lab + "_alt"] = serialize((cuts(a, z), z, j))
            region_stats[lab] = dict(
                first=len(f),
                second=len(g),
                alt_sweeps=steps,
                changes=int(np.sum(y != x)),
            )
    for row in data.values():
        direct(a, row)
    return dict(
        data=data,
        widths=[len(b) for b in blocks],
        masks=value_digest([b.tolist() for b in blocks]),
        region=region_stats,
        seconds=elapsed,
        trace=trace,
    )


def warm():
    # Trigger numba compilation on a negligible, synthetic graph, outside timing.
    from .data import matrix

    a = matrix(4, np.array([0, 2]), np.array([1, 3]), np.array([-1, 1]))
    masks(a, "warm", 1)
    serial(a, "warm", 1, 111)


def one(item):
    n, name, b = item
    a = graph(name)
    done = {}
    for s in SEEDS:
        p = path(n, name, s)
        task = dict(name=name, s=s, rev=value_digest(b), file=INDEX[name][0])
        if p.exists():
            require(load(p)["task"] == task, "stale choice")
        else:
            record = choose(n, name, s, a)
            save(p, dict(task=task, **record))
        done[p.name] = digest(p)
    return done


def run(n):
    b = binding(n)
    warm()
    jobs = [(n, name, b) for name in sorted(INDEX, key=lambda k: -INDEX[k][1])]
    result = {}
    with ProcessPoolExecutor(6, initializer=warm) as pool:
        for i, d in enumerate(pool.map(one, jobs), 1):
            result.update(d)
            if i % 10 == 0:
                print("PROGRESS", n, i, len(INDEX), flush=True)
    require(len(result) == len(INDEX) * len(SEEDS), "count")
    sha = sealed(root(n) / "frozen.json", dict(binding=b, hashes=result))
    print("FROZEN", n, len(result), sha)


if __name__ == "__main__":
    action = sys.argv[1]
    n = int(sys.argv[2])
    if action == "status":
        print(
            n, len(list((root(n) / "choices").glob("*.json"))), len(INDEX) * len(SEEDS)
        )
    else:
        with worker_lock(root(n) / "worker.lock"):
            if action == "run":
                run(n)
            elif action == "report":
                from .report import report

                report(n)
            else:
                raise ValueError(action)
