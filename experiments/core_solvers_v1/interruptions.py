"""Secondary diagnostics for short CP-SAT calls and externally stopped solver calls."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
from zipfile import ZipFile

import numpy as np
from experiments.chain_scale_v1.audit import SEEDS, key, need
from experiments.chain_witness_v1.audit import rows, integrity
from qihc.experiment_runtime.paired_audit import check_equal

FROZEN = "6fb25a270e85135752481162520c6d5abe9b4a4e6c421cbd9905f45bc5358d38"
GENERAL = {"cp", "scip", "highs"}
ALL = GENERAL | {"tabu", "sa", "burer"}
STEPS = re.compile(r"^\S+\+08:00 (\d+) (\d+) 144 (\d+)$")
ERROR = re.compile(r"^ValueError: cp early stop at ([.0-9]+) ms$")


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_events(lines, j, names, log):
    done = 0
    result = []
    complete = 0
    for line in lines:
        line = line.strip()
        if line.startswith("Invocation "):
            need(done == 0, "unexpected resume point")
        m = STEPS.fullmatch(line)
        if m:
            a, b, v = map(int, m.groups())
            need(v == done + 6 and b == (v + 17) // 18 and a == j, "progress sequence")
            done = v
        fail = ERROR.fullmatch(line)
        if fail:
            took = float(fail[1])
            need(0 < took < 500 and done < 2592, "premature return")
            group = done // 6
            result.append(
                dict(
                    log=log,
                    shard=j,
                    complete_groups=group,
                    graph=names[group // 3],
                    seed=SEEDS[group % 3],
                    elapsed=took,
                )
            )
            done = 0
        if line.startswith("FINISHED"):
            need(done == 2592 and int(line.split()[1]) == j, "shard completion")
            complete += 1
        if "Error:" in line and not fail:
            raise ValueError("Another interruption in " + log)
    need(complete <= 1 and done == (2592 if complete else 0), "incomplete log " + log)
    return result, complete


def schedule(plan, prior=None):
    need(sha(plan) == FROZEN, "solver plan")
    upstream = json.loads(plan.read_text(encoding="utf-8"))["upstream"]
    if prior is None:
        prior = plan.parent.parent / "E005-1.145_profile" / "plan.json"
    need(sha(prior) == upstream, "prior dispatch plan")
    return upstream, json.loads(prior.read_text(encoding="utf-8"))["dispatch"]


def extract(folder, plan, prior=None):
    upstream, tasks = schedule(plan, prior)
    seen = set()
    logfiles = {}
    data = []
    for f in sorted(folder.glob("core-*.log")):
        label = f.stem
        match = re.fullmatch(r"core-([0123])(?:r\d+)?", label)
        if not match:
            continue
        j = int(match[1])
        need(j not in seen, "log after completion")
        names = [k for k, v in tasks.items() if v == j]
        need(len(names) == 144, "worker size")
        random.Random(key("E005-1.148", "shard", j)).shuffle(names)
        failures, success = source_events(
            f.read_text(encoding="utf-8-sig").splitlines(), j, names, label
        )
        logfiles[f.name] = sha(f)
        data.extend(failures)
        if success:
            seen.add(j)
    need(seen == set(range(4)), "four completed workers")
    return dict(plan=FROZEN, schedule=upstream, logs=logfiles, failed=data)


def sensitivity(data, controls, clock=None):
    affected = {(r["graph"], r["seed"]) for r in data["failed"]}
    eligible = defaultdict(dict)
    stopped = set()
    sizes = {}
    heat = {}
    with ZipFile(controls) as z:
        integrity(z)
        for r in rows(z, "timings"):
            u = r["graph"], int(r["seed"])
            scores = eligible[u]
            a = r["arm"]
            need(a in ALL and a not in scores, "control row")
            scores[a] = int(r["cut"])
            scores["cyclic3"] = int(r["cyclic3"])
            heat[u] = int(r["heat3"])
            sizes[u] = int(r["m"])
            if r["status"] == "EXTERNAL_STOP":
                stopped.add(u)
    need(
        len(eligible) == 1728
        and all(set(v) == ALL | {"cyclic3"} for v in eligible.values())
        and affected <= set(eligible),
        "all controls",
    )
    marked = affected | stopped
    drop = {u[0] for u in marked}

    def gap(series, arms):
        full = []
        best = []
        restricted = []
        for u, scores in eligible.items():
            rate = 100.0 / sizes[u]
            baseline = max(scores[a] for a in arms)
            delta = rate * (series[u] - baseline)
            full.append(delta)
            best.append(rate * (series[u] - sizes[u]) if u in marked else delta)
            if u[0] not in drop:
                restricted.append(delta)
        return dict(
            observed=float(np.mean(full)),
            perfect=float(np.mean(best)),
            unmarked_graphs=float(np.mean(restricted)) if restricted else None,
        )

    diff = dict(
        heat_general=gap(heat, GENERAL), heat_portfolio=gap(heat, ALL | {"cyclic3"})
    )
    if clock is not None:
        with ZipFile(clock) as z:
            integrity(z)
            new = {
                (r["graph"], int(r["seed"])): int(r["original_cut"])
                for r in rows(z, "timings")
                if r["k"] == "4096" and r["tag"] == "gold" and r["arm"] == "neutral"
            }
        need(set(new) == set(eligible), "clock score set")
        diff["neutral_portfolio"] = gap(new, ALL | {"cyclic3"})
    return dict(
        early_returns=len(data["failed"]),
        unique_trials=len(affected),
        external_stops=len(stopped),
        affected_trials=len(marked),
        affected_graphs=len(drop),
        remaining_graphs=576 - len(drop),
        contrasts=diff,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("controls", type=Path)
    p.add_argument("snapshot", type=Path)
    p.add_argument("--original-logs", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--upstream-plan", type=Path)
    p.add_argument("--clock", type=Path)
    args = p.parse_args()
    if args.original_logs is not None:
        new = extract(args.original_logs, args.plan, args.upstream_plan)
        new["inputs"] = dict(
            controls=sha(args.controls), clock=sha(args.clock) if args.clock else None
        )
        new["summary"] = sensitivity(new, args.controls, args.clock)
        if not args.snapshot.exists():
            args.snapshot.write_text(
                json.dumps(new, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
        else:
            need(
                new == json.loads(args.snapshot.read_text(encoding="utf-8")),
                "existing snapshot",
            )
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))
    need(
        snapshot["inputs"]
        == dict(
            controls=sha(args.controls), clock=sha(args.clock) if args.clock else None
        ),
        "archives",
    )
    stats = sensitivity(snapshot, args.controls, args.clock)
    check_equal(stats, snapshot["summary"], "retry checks")
    print("VERIFIED", sha(args.snapshot), stats)


if __name__ == "__main__":
    main()
