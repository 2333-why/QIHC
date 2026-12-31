"""Reproduce each short-budget winner and certify conservative all-order bounds."""

import argparse
import ctypes as C
from functools import lru_cache
from pathlib import Path
import numpy as np
from experiments.scale_cut_v1.engines import restore, blob, need
from experiments.scale_transfer_v1.report import save_table
from qihc.experiment_runtime.storage import load, digest
from .audit import Source, SEEDS, graphs, unique, local_witness
from .build_replay import LIB


@lru_cache(None)
def observer():
    need(load(LIB.parent / "built.json")["binary"] == digest(LIB), "observer library")
    h = C.CDLL(str(LIB))
    i, ptr = C.c_int, C.c_void_p
    h.replay_cut.argtypes = [i, i, ptr, ptr, C.c_uint, ptr, C.c_longlong, ptr, ptr]
    return h


def replay(e, seed, visits, warm, y):
    n = len(warm)
    a = 2 * warm.astype(np.int32) - 1
    b = 2 * y.astype(np.int32) - 1
    stat = np.zeros(16, dtype=np.int32)
    masks = np.zeros((3, n), dtype=np.uint8)
    need(e.dtype == np.int32 and e.flags.c_contiguous and len(y) == n, "input")
    ret = observer().replay_cut(
        n,
        len(e),
        e.ctypes.data,
        a.ctypes.data,
        seed,
        b.ctypes.data,
        visits,
        stat.ctypes.data,
        masks.ctypes.data,
    )
    need(ret == 0, "cannot reproduce winning state: " + str(ret))
    return dict(
        kind=["warm", "restart", "block"][stat[0]],
        sweep=int(stat[1]),
        width=int(stat[2]),
        lane=int(stat[3]),
        before_cut=int(stat[4]),
        draw_cut=int(stat[5]),
        order_cut=int(stat[6]),
        best_cut=int(stat[7]),
        through_winner=int(stat[8]),
        unchanged=int(stat[9]),
        step=int(stat[10]),
        stop=["", "matched", "later", "end"][stat[11]],
        whole_sweeps=int(stat[12]),
        upper=int(stat[13]),
        observed=int(stat[14]),
        color=int(stat[15]),
        before=blob(masks[0]),
        draw=blob(masks[1]),
        active=blob(masks[2]),
    )


def reproduce(src):
    def key(r):
        return (r["instance"], int(r["seed"]))

    runs = unique((r for r in src.rows("matched_runs") if r["method"] == "heat"), key)
    pts = unique(
        (
            r
            for r in src.rows("matched_points")
            if r["method"] == "heat"
            and r["clock"] == "inclusive"
            and r["cap_ms"] == "25"
        ),
        key,
    )
    keys = {r["initial_key"] for r in runs.values()} | {
        r["decision_key"] for r in pts.values()
    }
    masks = {
        d["sha256"]: d["packed"]
        for d in src.rows("matched_decisions")
        if d["sha256"] in keys
    }
    data = []
    for name, n, edges in graphs(src):
        e = np.ascontiguousarray(edges.T, dtype=np.int32)
        for s in SEEDS:
            run = runs.pop((name, s))
            x = pts.pop((name, s))
            init = restore(masks[run["initial_key"]], n)
            y = restore(masks[x["decision_key"]], n)
            item = replay(e, int(run["rng"]), int(run["visits"]), init, y)
            local_witness(item, n, edges, y, int(x["cut"]), int(x["model_value"]))
            data.append(
                dict(
                    instance=name,
                    seed=s,
                    decision_key=x["decision_key"],
                    cut=int(x["cut"]),
                    **item,
                )
            )
    need(not runs and not pts and len(data) == 216, "coverage")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument(
        "--save",
        type=Path,
        help="New directory for the witness CSV. Omit for exact comparison.",
    )
    args = p.parse_args()
    src = Source(args.evidence)
    data = reproduce(src)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        print("replay", save_table(args.save / "matched_witnesses.csv", data))
    else:
        stored = list(src.rows("matched_witnesses"))
        need(
            stored == [{k: str(v) for k, v in d.items()} for d in data],
            "trajectory witness conflict",
        )
    print("decisions", len(data))
    for k in ["order_cut", "through_winner", "upper"]:
        v = np.array([d["cut"] - d[k] for d in data])
        print(
            k,
            int((v > 0).sum()),
            int((v == 0).sum()),
            int((v < 0).sum()),
            "total strict edge gains",
            int(v[v > 0].sum()),
        )
