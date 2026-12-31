"""Create anonymous tables of graph pairs, decisions and their two clocks."""

import argparse
from pathlib import Path
from contextlib import ExitStack

import numpy as np
from experiments.scale_cut_v1.engines import blob, need
from experiments.scale_cut_v1.study import rng_seed
from experiments.scale_transfer_v1.export import Tables
from qihc.experiment_runtime.storage import digest, load
from .study import ROOT, plan, trials, BUDGETS
from .graphs import descriptor, KINDS, PAIRS, SIZE
from .report import CLOCKS
from .engines import OBS


def graph_rows(tab):
    p, _ = plan()
    for t in PAIRS:
        ids, x, vertical = descriptor(t)
        meta = p["items"][t]
        for kind in KINDS:
            tab.write(
                "graphs",
                pair=t,
                topology=kind,
                n=p["n"],
                m=p["m"],
                negative=meta["negative"],
                squares=meta["squares"][kind],
                graph_sha256=meta["hashes"][kind],
            )
        need(SIZE == 256, "map width")
        for r, labels in enumerate(ids.reshape(SIZE, SIZE)):
            tab.write(
                "wiring",
                pair=t,
                row=r,
                vertices=labels.astype("<u2").tobytes().hex(),
                right=blob(x[0, r] > 0),
                down=blob(x[1, r] > 0),
                destinations=vertical[r].astype("u1").tobytes().hex(),
            )


def data_rows(tab):
    report = load(ROOT / "report.json")
    need(
        report["frozen"] == digest(ROOT / "frozen.json")
        and report["table"] == digest(ROOT / "scores.csv"),
        "source",
    )
    for t, k, s, core, meta, first, arms in trials():
        for a, r in arms.items():
            tab.write(
                "runs",
                pair=t,
                topology=k,
                seed=s,
                method=a,
                core=core,
                order=1 + first["order"].index(a),
                rng=rng_seed("search", t, s),
                initial_key=tab.save_mask(first["x"]),
                initial_ms=first["warm_ms"],
                setup_ms=r["prep_ms"],
                elapsed_ms=r["solve_ms"],
                visits=r["visits"],
                updates=r["updates"],
                checkpoints=r.get("checkpoints", ""),
                merges=r.get("merges", ""),
                joint_wins=r.get("joint_wins", ""),
            )
            for clock, field, suffix in CLOCKS:
                for j, cap in enumerate(BUDGETS):
                    x = r[field][j]
                    extras = {}
                    for label in ("base", "pool"):
                        y = r[label + suffix][j] if a in OBS else None
                        extras[label + "_key"] = tab.save_mask(y["x"]) if y else ""
                        extras[label + "_ms"] = y["ms"] if y else ""
                        extras[label + "_cut"] = y["v"] if y else ""
                    tab.write(
                        "points",
                        pair=t,
                        topology=k,
                        seed=s,
                        method=a,
                        clock=clock,
                        cap_ms=cap,
                        initial=first["v"],
                        decision_key=tab.save_mask(x["x"]),
                        found_ms=x["ms"],
                        cut=x["v"],
                        satisfied=x["v"] + meta["negative"],
                        **extras,
                    )
    need(report["rows"] == tab.counts["points"], "coverage")
    for k, d in report["groups"].items():
        top, clock, cap = k.split("-")
        for a, v in d.items():
            tab.write("summary", topology=top, clock=clock, cap_ms=cap, method=a, **v)
    for name, v in report["tests"].items():
        tab.write("contrasts", contrast=name, **v)


def export(target):
    target.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        tab = Tables(target, stack, prefix="topology")
        graph_rows(tab)
        data_rows(tab)
    for s, n in tab.counts.items():
        f = target / ("topology_" + s + ".csv")
        print(f.name, n, f.stat().st_size, digest(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    export(p.parse_args().target)
