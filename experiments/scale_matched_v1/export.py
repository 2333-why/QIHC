"""Export reconstructible 1024-lifts, decisions and measured clocks after locking."""

import argparse, csv, json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from experiments.scale_transfer_v1.export import Tables
from experiments.scale_transfer_v1.graphs import lift
from experiments.scale_cut_v1 import study as base
from experiments.scale_cut_v1.engines import need
from qihc.experiment_runtime.storage import digest, load
from .study import ROOT, state, K, LABEL, trials, BUDGETS
from .report import FIELDS


def graphs(writer):
    p, source, _ = state()
    for x in p["items"]:
        name = x["template"]
        n, e = lift(LABEL + ":" + name, source[name], K)
        seed = base.rng_seed("vertex", LABEL, name, K)
        perm = np.random.default_rng(seed).permutation(n).astype("<u2")
        need(n < 65536 and n == x["n"] and len(e) == x["m"], "size")
        writer.write(
            "graphs",
            instance=x["id"],
            template=name,
            vertices=n,
            edges=len(e),
            copies=K,
            vertex_ids=perm.tobytes().hex(),
            graph_sha256=x["graph"],
        )
        for a in e.reshape(-1, K, 3):
            u, v, w = map(int, a[0])
            writer.write(
                "matchings",
                instance=x["id"],
                u=u // K,
                v=v // K,
                weight=w,
                permutation=json.dumps((a[:, 1] % K).tolist(), separators=(",", ":")),
            )


def results(writer):
    report = load(ROOT / "report.json")
    need(
        report["frozen"] == digest(ROOT / "frozen.json")
        and report["table"] == digest(ROOT / "scores.csv"),
        "inputs",
    )
    with (ROOT / "scores.csv").open(encoding="utf-8", newline="") as f:
        points = csv.DictReader(f)
        count = 0
        for x, s, core, _, ini, arms in trials(True):
            name = x["id"]
            for method, row in arms.items():
                writer.write(
                    "runs",
                    instance=name,
                    seed=s,
                    method=method,
                    core=core,
                    order=ini["order"].index(method) + 1,
                    rng=base.rng_seed("search", name, s),
                    initial_key=writer.save_mask(ini["x"]),
                    initial_ms=ini["warm_ms"],
                    setup_ms=row["prep_ms"],
                    elapsed_ms=row["solve_ms"],
                    updates=row["updates"],
                    visits=row["visits"],
                )
                for field, clock in FIELDS:
                    if field not in row:
                        continue
                    label = method + ("_sample" if field.startswith("sample") else "")
                    for cap, cand in zip(BUDGETS, row[field], strict=True):
                        z = next(points)
                        count += 1
                        need(
                            (
                                z["instance"],
                                int(z["seed"]),
                                int(z["cap_ms"]),
                                z["clock"],
                                z["method"],
                                int(z["model_value"]),
                                float(z["found_ms"]),
                            )
                            == (name, s, cap, clock, label, cand["v"], cand["ms"]),
                            "join",
                        )
                        writer.write(
                            "points",
                            instance=name,
                            seed=s,
                            method=label,
                            clock=clock,
                            cap_ms=cap,
                            decision_key=writer.save_mask(cand["x"]),
                            found_ms=cand["ms"],
                            initial=z["initial"],
                            model_value=cand["v"],
                            cut=z["cut"],
                        )
        need(count == report["rows"] and next(points, None) is None, "count")
    for test, row in report["tests"].items():
        writer.write("contrasts", contrast=test, **row)
    for group, block in report["groups"].items():
        clock, cap = group.split("-")
        for a, row in block.items():
            writer.write("summary", clock=clock, cap_ms=cap, method=a, **row)


def export(path):
    path.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        w = Tables(path, stack, prefix="matched")
        graphs(w)
        results(w)
    for name, n in w.counts.items():
        print(name, n, digest(path / ("matched_" + name + ".csv")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    export(p.parse_args().destination)
