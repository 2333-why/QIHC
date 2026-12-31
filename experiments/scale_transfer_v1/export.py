"""Make anonymous CSV evidence from sealed results. No run depends on this exporter."""

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
import hashlib, json

from experiments.scale_cut_v1.engines import need
from experiments.scale_cut_v1.study import DEV, rng_seed
from qihc.experiment_runtime.storage import load, digest
from .study import get_plan, cases, inputs, verify_trial
from .timed import ARMS, BUDGETS


def mask_key(v):
    return hashlib.sha256(bytes.fromhex(v)).hexdigest()


class Tables:
    def __init__(self, root, stack, prefix="scale"):
        self.prefix = prefix
        self.root = root
        self.stack = stack
        self.streams = {}
        self.counts = {}
        self.keys = set()

    def write(self, kind, **values):
        if kind not in self.streams:
            path = self.root / (self.prefix + "_" + kind + ".csv")
            file = self.stack.enter_context(
                path.open("x", encoding="utf-8", newline="")
            )
            writer = csv.DictWriter(file, list(values), lineterminator="\n")
            writer.writeheader()
            self.streams[kind] = writer
            self.counts[kind] = 0
        self.streams[kind].writerow(values)
        self.counts[kind] += 1

    def save_mask(self, v):
        key = mask_key(v)
        if key not in self.keys:
            self.write("decisions", sha256=key, packed=v)
            self.keys.add(key)
        return key


def graph_rows(t, study, c, p):
    for i in p["items"]:
        n, e = inputs(p, c, i)
        k = i["k"]
        public = study == "gset"
        t.write(
            "graphs",
            instance=i["id"],
            source=study,
            template=i["template"],
            copies=k,
            vertices=n,
            edges=len(e),
            negative=int(sum(e[:, 2] < 0)),
            graph_sha256=i["graph"],
            file_sha256=c[i["id"]][0] if public else "",
            development=int(i["id"] in DEV),
        )
        if not public:
            for m in e.reshape(-1, k, 3):
                u, v, w = map(int, m[0])
                t.write(
                    "matchings",
                    instance=i["id"],
                    u=u // k,
                    v=v // k,
                    weight=w,
                    permutation=json.dumps(
                        (m[:, 1] % k).tolist(), separators=(",", ":")
                    ),
                )


def copy_panel(t, study):
    root, c, p, h = get_plan(study)
    report = load(root / "report.json")
    f = load(root / "frozen.json")
    need(
        f["plan"] == h
        and report["frozen"] == digest(root / "frozen.json")
        and report["table"] == digest(root / "scores.csv"),
        "unsealed report",
    )
    graph_rows(t, study, c, p)
    with (root / "scores.csv").open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cnt = 0
        for j, core in enumerate(p["cores"]):
            receipt = root / f"done-{j}.json"
            need(f["shards"][str(j)] == digest(receipt), "shard receipt")
            for (i, s), rec in zip(cases(p, j), load(receipt)["items"], strict=True):
                n, e = inputs(p, c, i)
                ini, rows = verify_trial(root, h, i, s, core, rec, n, e)
                for a in ARMS:
                    r = rows[a]
                    t.write(
                        "runs",
                        instance=i["id"],
                        seed=s,
                        method=a,
                        order=1 + ini["order"].index(a),
                        rng=rng_seed("search", i["id"], s),
                        core=core,
                        initial_key=t.save_mask(ini["x"]),
                        initial_ms=ini["warm_ms"],
                        setup_ms=r["prep_ms"],
                        elapsed_ms=r["solve_ms"],
                        exit_status=r["status"],
                        streamed=int(r.get("streamed", False)),
                        certified_within_limit=int(r["certified"]),
                        optimum=r["ub"] if r["certified"] else "",
                    )
                    for key in ("search", "total", "sample", "sample_total"):
                        if key not in r:
                            continue
                        method = a + ("_sample" if key.startswith("sample") else "")
                        clock = "inclusive" if "total" in key else "solver"
                        for cap, y in zip(BUDGETS, r[key], strict=True):
                            d = next(reader)
                            need(
                                (
                                    d["instance"],
                                    int(d["seed"]),
                                    int(d["cap_ms"]),
                                    d["clock"],
                                    d["method"],
                                    int(d["model_value"]),
                                )
                                == (i["id"], s, cap, clock, method, y["v"]),
                                "score join",
                            )
                            t.write(
                                "points",
                                instance=i["id"],
                                seed=s,
                                method=method,
                                clock=clock,
                                cap_ms=cap,
                                found_ms=y["ms"],
                                decision_key=t.save_mask(y["x"]),
                                initial=d["initial"],
                                model_value=d["model_value"],
                                cut=d["cut"],
                                satisfied=d["satisfied"],
                                repeated_optimum=d["repeated_optimum"],
                                proved_model=d["proved_model"],
                            )
                            cnt += 1
        need(next(reader, None) is None and cnt == report["rows"], "scores length")
    for name, r in report["tests"].items():
        t.write("contrasts", contrast=name, **r)
    for k, methods in report["groups"].items():
        sizes, clock, cap = k.split("-")
        for name, v in methods.items():
            r = {
                q: v.get(q, "")
                for q in [
                    "quality",
                    "heat_wins",
                    "draws",
                    "heat_losses",
                    "improved",
                    "proved",
                    "updated",
                    "with_repeat",
                    "beat_repeat",
                ]
            }
            t.write(
                "summary",
                source=study,
                copies=sizes,
                clock=clock,
                cap_ms=cap,
                method=name,
                **r,
            )


def export(path):
    path.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        t = Tables(path, stack)
        for panel in ("lift", "gset"):
            copy_panel(t, panel)
    for k, v in t.counts.items():
        print(k, v, digest(path / ("scale_" + k + ".csv")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    export(p.parse_args().destination)
