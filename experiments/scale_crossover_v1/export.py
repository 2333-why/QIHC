"""Anonymous post-seal decision and clock tables for the cyclic comparison."""

from contextlib import ExitStack
from pathlib import Path
import argparse

from qihc.experiment_runtime.storage import digest, load
from experiments.scale_cut_v1.engines import blob, need
from experiments.scale_transfer_v1.export import Tables
from .study import base, ROOT, GRAPHS, descriptor, plan, trials
from .engines import AUGMENTED


def export(target):
    target.mkdir(exist_ok=True, parents=True)
    p, _ = plan()
    report = load(ROOT / "report.json")
    need(
        report["frozen"] == digest(ROOT / "frozen.json")
        and report["table"] == digest(ROOT / "scores.csv"),
        "inconsistent reports",
    )
    with ExitStack() as files:
        out = Tables(target, files, "crossover")
        for name in GRAPHS:
            idx, sign, _ = descriptor(name)
            for r, row in enumerate(idx.reshape(256, 256)):
                out.write(
                    "grid",
                    graph=name,
                    row=r,
                    vertices=row.astype("<u2").tobytes().hex(),
                    right=blob(sign[0, r] > 0),
                    down=blob(sign[1, r] > 0),
                )
        for graph, seed, core, e, first, methods in trials():
            for arm, data in methods.items():
                keys = dict(graph=graph, seed=seed, method=arm)
                out.write(
                    "runs",
                    **keys,
                    core=core,
                    order=first["order"].index(arm) + 1,
                    rng=base.rng_seed("search", graph, seed),
                    graph_sha256=p["hashes"][graph],
                    initial_key=out.save_mask(first["x"]),
                    initial_cut=first["v"],
                    initial_ms=first["warm_ms"],
                    setup_ms=data["prep_ms"],
                    elapsed_ms=data["solve_ms"],
                    visits=data["visits"],
                    updates=data["updates"],
                    checkpoints=data.get("checkpoints", 0),
                    merges=data.get("merges", 0),
                    joint_wins=data.get("joint_wins", 0),
                )
                for clock, key, suf in (
                    ("inclusive", "total", "_total"),
                    ("solver", "search", ""),
                ):
                    cols = {}
                    for part in ("base", "pool"):
                        other = data[part + suf][0] if arm in AUGMENTED else None
                        cols[part + "_key"] = out.save_mask(other["x"]) if other else ""
                        cols[part + "_ms"] = other["ms"] if other else ""
                        cols[part + "_cut"] = other["v"] if other else ""
                    x = data[key][0]
                    out.write(
                        "points",
                        **keys,
                        clock=clock,
                        cap_ms=2000,
                        decision_key=out.save_mask(x["x"]),
                        found_ms=x["ms"],
                        cut=x["v"],
                        satisfied=x["v"] + int((e[:, 2] < 0).sum()),
                        **cols,
                    )
        need(out.counts["runs"] == report["rows"], "coverage")
        for name, row in report["groups"].items():
            out.write("summary", method=name, **row)
        for name, row in report["tests"].items():
            out.write("contrasts", contrast=name, **report["counts"][name], **row)
    for part, count in out.counts.items():
        file = target / ("crossover_" + part + ".csv")
        print(file.name, count, digest(file))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    export(parser.parse_args().target)
