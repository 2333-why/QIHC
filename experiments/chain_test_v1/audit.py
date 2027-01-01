"""Independently validate the anonymous evidence without loading weights or private files."""

from collections import Counter, defaultdict
from io import StringIO, TextIOWrapper
import csv
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from experiments.paper_evidence_v1.feedback import corrected
from experiments.paper_evidence_v1.questions import fields, incidence, payload_of, solve
from experiments.paper_evidence_v1.verify import check

TAGS = ("sft", "replay", "equal", "fresh", "compiler")
END = (
    "raw",
    "late",
    "native",
    "full",
    "local",
    "sample",
    "pre_raw",
    "pre_late",
    "pre_native",
    "pre_full",
)
BOUND = ("explicit", "orders", "faces")
CONTRASTS = (
    ("recoverable", "fresh", "exact", "sft", "exact"),
    ("training", "fresh", "full", "sft", "full"),
    ("augmentation", "fresh", "full", "replay", "full"),
    ("weights", "fresh", "full", "equal", "full"),
    ("feedback", "fresh", "full", "fresh", "raw"),
    ("control", "fresh", "full", "fresh", "local"),
    ("readout", "fresh", "full", "fresh", "sample"),
    ("beyond_orders", "fresh", "pre_native", "fresh", "orders"),
)


def cut(mask, edges):
    return sum(((mask >> i) ^ (mask >> j)) & 1 for i, j in edges)


def read(z, name):
    with (
        z.open(name + ".csv") as s,
        TextIOWrapper(s, encoding="utf-8", newline="") as f,
    ):
        yield from csv.DictReader(f)


def confirm(z):
    names = set(z.namelist())
    check(len(names) == len(z.namelist()) == 7, "number of files")
    lines = z.read("SHA256SUMS").decode("ascii").splitlines()
    checks = {s[66:]: s[:64] for s in lines}
    check(
        len(checks) == len(lines) == 6 and set(checks) == names - {"SHA256SUMS"},
        "manifest",
    )
    for name, h in checks.items():
        check(
            Path(name).name == name and hashlib.sha256(z.read(name)).hexdigest() == h,
            name,
        )
    return json.loads(z.read("summary.json"))


def cases(z):
    graphs = {}
    for g in read(z, "graphs"):
        n = int(g["n"])
        graph = g["graph"]
        p = payload_of(g["question"])
        edges = p["undirected edges"]
        opt = set(solve("MAXCUT", n, p))
        check(
            graph not in graphs and sorted(opt) == json.loads(g["masks"]), "all optima"
        )
        check(
            opt and {cut(x, edges) for x in opt} == {int(g["optimum"])}, "cut objective"
        )
        check(
            len(edges)
            == int(g["edges"])
            == (n if int(g["density"]) == 0 else 5 * n // 3),
            "edge count",
        )
        graphs[graph] = dict(
            n=n,
            e=edges,
            opt=opt,
            ideal=incidence("MAXCUT", n, p),
            text=g["question"],
            cell=(n, int(g["density"]), int(g["wording"])),
        )
    check(
        len(graphs) == 576
        and Counter(g["cell"] for g in graphs.values())
        == Counter(
            {(n, d, t): 24 for n in (15, 21, 27) for d in (0, 1) for t in range(4)}
        ),
        "stratification",
    )
    return graphs


def programs(z, graphs):
    stats = defaultdict(Counter)
    predictions = {}
    for r in read(z, "programs"):
        name, t = r["graph"], r["writer"]
        g = graphs[name]
        m = fields(json.loads(r["program"]))
        check(t in TAGS and (name, t) not in predictions, "unique writer")
        check(int(r["parsed"]) == int(m is not None), "parse flag")
        if t == "compiler":
            check(m == g["ideal"] and r["prompt"] == r["completion"] == "0", "compiler")
        else:
            check(int(r["prompt"]) > 0 and 0 < int(r["completion"]) <= 4096, "tokens")
        ok = bool(
            m
            and m[0] == g["ideal"][0]
            and not m[4]
            and not m[5]
            and len([q for q in m[3] if q[0] != q[1] and q[2]])
            < g["n"] * (g["n"] - 1) // 2
        )
        check(ok == int(r["usable"]), "writer contract")
        draft = m if ok else None
        kind, fixed = corrected(g["text"], draft)
        if ok:
            check(kind == r["kind"], "feedback kind")
        check(
            int(r["exact"]) == int(fixed == g["ideal"])
            and int(r["draft"]) == int(draft == g["ideal"]),
            "program identity",
        )
        pairs = [] if not draft else draft[3]
        gold = g["ideal"][3]
        check(
            int(r["support"]) == int([e[:2] for e in pairs] == [e[:2] for e in gold]),
            "support",
        )
        check(
            int(r["interactions"])
            == int(bool(draft and draft[1] == "max" and pairs == gold)),
            "interactions",
        )
        check(
            int(r["reversed"])
            == int(
                bool(
                    draft
                    and draft[1] == "max"
                    and pairs == [[i, j, -w] for i, j, w in gold]
                )
            ),
            "reversed sign",
        )
        for k in (
            "prompt",
            "completion",
            "exact",
            "draft",
            "parsed",
            "usable",
            "support",
            "interactions",
            "reversed",
        ):
            stats[t][k] += int(r[k])
        predictions[name, t] = (ok, int(fixed == g["ideal"]))
    check(len(predictions) == len(graphs) * len(TAGS), "writer coverage")
    return stats, predictions


def verify_answer(r, g, k, ok):
    m = r[k + "_mask"]
    check(bool(m) == ok, "invalid counts")
    if not ok:
        check(r[k + "_cut"] == "", "empty decision")
        return 0
    x = int(m)
    check(
        0 <= x < 2 ** g["n"] and cut(x, g["e"]) == int(r[k + "_cut"]), "recount edges"
    )
    return int(x in g["opt"])


def counts(z, graphs, program):
    series = {}
    wins = 0
    agree = {}
    for r in read(z, "returns"):
        graph, t, s = r["graph"], r["writer"], int(r["seed"])
        key = (graph, t, s)
        check(key not in series and 240301 <= s <= 240316, "unique trial")
        ok, exact = program[graph, t]
        g = graphs[graph]
        hits = {k: verify_answer(r, g, k, ok) for k in END}
        bounds = {k: int(r[k + "_hit"]) for k in BOUND}
        check(
            all(v in (0, 1) for v in bounds.values())
            and hits["pre_raw"]
            <= bounds["explicit"]
            <= bounds["orders"]
            <= bounds["faces"]
            <= ok,
            "oracle containment",
        )
        check(
            hits["pre_native"] <= bounds["faces"]
            and (not exact or hits["pre_native"] == bounds["faces"]),
            "conditional optimum",
        )
        check(all(r[k + "_hit"] == str(v) for k, v in hits.items()), "true hits")
        if exact:
            a = tuple(r[k + "_mask"] for k in ("full", "local", "sample", "pre_full"))
            check(
                agree.setdefault((graph, s), a) == a, "same program gives same returns"
            )
        w = json.loads(r["witness"])
        check(
            (w is not None) == (hits["pre_native"] > bounds["orders"]), "strict witness"
        )
        if w:
            extra = (w["start"] ^ int(r["pre_native_mask"])) & ~(w["start"] ^ w["draw"])
            check(
                0 < extra == w["unsampled"] and extra & ~(w["low"] ^ w["high"]) == 0,
                "unsampled bit",
            )
            wins += 1
        series[key] = dict(**hits, **bounds)
    check(len(series) == 576 * 5 * 16, "trial coverage")
    return series, wins


def statistics(graphs, program, series):
    names = sorted(graphs)

    def values(t, k):
        if k == "exact":
            return np.array([[program[g, t][1]] for g in names])
        return np.array(
            [[series[g, t, s][k] for s in range(240301, 240317)] for g in names]
        )

    parts = [values(t, k) - values(u, j) for _, t, k, u, j in CONTRASTS]
    units = np.stack([p.sum(1) for p in parts], axis=1)
    n = np.array([p.size for p in parts])
    cells = defaultdict(list)
    for i, g in enumerate(names):
        cells[graphs[g]["cell"]].append(i)
    groups = np.array([cells[k] for k in sorted(cells)])
    rs = np.random.default_rng(143)
    boot = []
    for _ in range(100):
        idx = rs.integers(0, 24, (100, 24, 24))
        picks = np.take_along_axis(groups[None], idx, axis=2).reshape(100, -1)
        boot.extend(units[picks].sum(1) * 100 / n)
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    extreme = np.ones(len(parts), dtype=int)
    for _ in range(100):
        signs = 2 * rs.integers(0, 2, (100, len(names))) - 1
        extreme += (np.abs(signs @ units) >= np.abs(units.sum(0))).sum(0)
    p = extreme / 10001
    adj = np.zeros_like(p)
    order = np.argsort(p)
    adj[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    )
    for i, ((label, *_), z) in enumerate(zip(CONTRASTS, parts, strict=True)):
        yield label, dict(
            n=int(n[i]),
            wins=int((z > 0).sum()),
            losses=int((z < 0).sum()),
            graphs_won=int((units[:, i] > 0).sum()),
            graphs_lost=int((units[:, i] < 0).sum()),
            delta=float(z.sum() * 100 / n[i]),
            low=low[i],
            high=high[i],
            p=p[i],
            holm=adj[i],
        )


def audit(path):
    with ZipFile(path) as z:
        report = confirm(z)
        graphs = cases(z)
        metadata, pr = programs(z, graphs)
        series, wins = counts(z, graphs, pr)
        for t in TAGS:
            results = Counter()
            for (g, tag, s), hits in series.items():
                if tag == t:
                    results.update(hits)
            results["exact"] = metadata[t]["exact"]
            check(
                report["totals"][t]
                == dict(totals=dict(results), details=dict(metadata[t])),
                "reported counts",
            )
        rows = list(read(z, "contrasts"))
        check(len(rows) == len(report["tests"]) == 8, "eight contrasts")
        for (k, stats), r in zip(statistics(graphs, pr, series), rows, strict=True):
            check(
                k == r["test"]
                and all(abs(float(r[a]) - v) < 1e-10 for a, v in stats.items()),
                "estimation from tables",
            )
            summary = report["tests"][k]
            cmp = {**summary, "low": summary["ci"][0], "high": summary["ci"][1]}
            check(
                all(abs(cmp[a] - v) < 1e-10 for a, v in stats.items()),
                "summary contrast",
            )
        print(
            "AUDITED",
            len(graphs),
            len(pr),
            len(series),
            wins,
            "witnesses",
            len(rows),
            "tests",
        )


if __name__ == "__main__":
    audit(sys.argv[1])
