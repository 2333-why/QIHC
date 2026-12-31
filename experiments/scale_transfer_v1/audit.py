"""Independently check the paper tables, using only Python, NumPy and Gset files.

No optimizer, raw result tree, CSV exporter or private library is imported.
Inputs can be the unzipped evidence folder or the CSV evidence archive.
"""

from collections import defaultdict, Counter
from pathlib import Path
import argparse, csv, hashlib, io, json, zipfile
import numpy as np

TIMES = [25, 100, 500, 2000]
SEEDS = [17, 29, 43]
GENERAL = ["cp", "highs", "scip"]
SPECIAL = ["sa", "tabu", "burer"]
METHODS = ["heat", "metro", *SPECIAL, *GENERAL]
ALL = METHODS + ["heat_sample", "metro_sample"]
CLOCKS = ["solver", "inclusive"]


def check(x, label):
    if not x:
        raise ValueError(label)


def sha(b):
    return hashlib.sha256(b).hexdigest()


class Source:
    def __init__(self, path):
        self.path = Path(path)

    def rows(self, name):
        filename = name + ".csv"
        if self.path.is_dir():
            with (self.path / filename).open(
                encoding="utf-8-sig", newline=""
            ) as stream:
                yield from csv.DictReader(stream)
        else:
            with (
                zipfile.ZipFile(self.path) as z,
                z.open(filename) as item,
                io.TextIOWrapper(item, encoding="utf-8-sig", newline="") as stream,
            ):
                yield from csv.DictReader(stream)


def pinned_inputs(source):
    graphs = {r["graph"]: r for r in source.rows("prospective_graphs")}
    base = {}
    for r in source.rows("prospective_programs"):
        if r["writer"] != "continued":
            continue
        name = r["graph"]
        row = graphs[name]
        n = int(row["n"])
        opt = int(row["opt"])
        e = json.loads(row["question"].strip().splitlines()[-1])["undirected edges"]
        weights = Counter()
        obj = json.loads(r["program"])["objective"]
        for i, j, c in obj["quadratic"]:
            weights[min(i, j), max(i, j)] += c / 2 if obj["sense"] == "min" else -c / 2
        check(set(weights) == set(map(tuple, e)) and len(weights) == len(e), "support")
        check(all(w in (1, 2) for w in weights.values()), "unexpected weight")
        # Validate the base certificates supplied with the earlier study.
        for x in json.loads(row["masks"]):
            check(
                sum(((x >> i) ^ (x >> j)) & 1 for i, j in e) == opt,
                "base optimum witness",
            )
        base[name] = (n, opt, weights)
    check(
        len(base) == len(graphs) == 72
        and sum(len(row[2]) for row in base.values()) == 2971,
        "template coverage",
    )
    return base


def matchings(source, base):
    table = defaultdict(dict)
    for r in source.rows("scale_matchings"):
        label = r["instance"]
        u, v = int(r["u"]), int(r["v"])
        name, ks = label.split("x")
        k = int(ks)
        check(label == f"{name}x{k}" and k in (1, 16, 128, 512), "factor")
        check(
            (u, v) not in table[label]
            and base[name][2][(u, v)] == int(r["weight"])
            and int(r["weight"]) > 0,
            "weight",
        )
        order = json.loads(r["permutation"])
        check(len(order) == k and sorted(order) == list(range(k)), "perfect matching")
        table[label][u, v] = np.asarray(order, dtype=np.int32)
    check(len(table) == 288, "lifts")
    return table


def public_file(file, raw_hash, n, m):
    b = file.read_bytes()
    check(sha(b) == raw_hash, "public input digest")
    a = np.fromstring(b.decode("ascii"), dtype=np.int32, sep=" ")
    check((int(a[0]), int(a[1])) == (n, m), "public size")
    a = a[2:].reshape(m, 3)
    a[:, :2].sort(axis=1)
    a[:, :2] -= 1
    check((np.abs(a[:, 2]) == 1).all() and np.all(a[:, 0] < a[:, 1]), "signed edges")
    return a[np.lexsort((a[:, 1], a[:, 0]))]


def generate(r, folder, base, links):
    n, m = int(r["vertices"]), int(r["edges"])
    label = r["instance"]
    t = r["template"]
    k = int(r["copies"])
    if r["source"] == "gset":
        check(
            label == t
            and k == 1
            and t in {"G" + str(i) for i in [*range(1, 68), 70, 72, 77, 81]},
            "public id",
        )
        e = public_file(folder / label, r["file_sha256"], n, m)
        repeat = None
    else:
        check(r["source"] == "lift" and label == t + "x" + str(k), "lift label")
        n0, opt, weights = base[t]
        check(
            n0 * k == n and len(weights) * k == m and set(weights) == set(links[label]),
            "cover",
        )
        e = np.concatenate(
            [
                np.column_stack(
                    (
                        k * u + np.arange(k),
                        k * v + links[label][u, v],
                        np.full(k, weights[u, v]),
                    )
                )
                for u, v in sorted(weights)
            ]
        ).astype(np.int32)
        repeat = k * opt
    check(sha(e.astype("<i4").tobytes()) == r["graph_sha256"], "workload hash")
    check((e[:, 2] < 0).sum() == int(r["negative"]), "negative count")
    return e.T, repeat


def evaluate(packed, n, edges, lifted):
    check(len(packed) == (n + 7) // 8, "decision width")
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")
    check(not bits[n:].any(), "padding")
    i, j, w = edges
    crossed = bits[i] ^ bits[j]
    score = int(w[crossed == 1].sum())
    cut = int(crossed.sum()) if lifted else score
    satisfied = cut if lifted else int((crossed == (w > 0)).sum())
    return score, cut, satisfied


def run_groups(source):
    by = defaultdict(dict)
    for row in source.rows("scale_runs"):
        g = row["instance"]
        key = int(row["seed"]), row["method"]
        check(key not in by[g], "duplicate measurement")
        by[g][key] = row
    needkeys = {(s, a) for s in SEEDS for a in METHODS}
    for r in by.values():
        check(set(r) == needkeys, "all seeds and methods")
        for s in SEEDS:
            values = [r[s, a] for a in METHODS]
            check(
                len(
                    {
                        (row["initial_key"], row["initial_ms"], row["rng"], row["core"])
                        for row in values
                    }
                )
                == 1,
                "common incumbent",
            )
            check(
                {int(row["order"]) for row in values} == set(range(1, 9)),
                "solver order",
            )
    return by


def certificate_ok(name, elapsed, bound, objective):
    # All coefficients and every feasible objective are integers. An LP-based
    # dual bound can carry roundoff, but never discount a late certificate.
    return (
        name in GENERAL
        and 0 <= elapsed <= 2000
        and abs(float(bound) - int(objective)) <= 1e-9
    )


def verify(source, folder):
    base = pinned_inputs(source)
    match = matchings(source, base)
    graphs = {r["instance"]: r for r in source.rows("scale_graphs")}
    experiments = run_groups(source)
    masks = {}
    for r in source.rows("scale_decisions"):
        b = bytes.fromhex(r["packed"])
        key = sha(b)
        check(r["sha256"] == key and key not in masks, "mask digest")
        masks[key] = b
    grouped = defaultdict(dict)
    for r in source.rows("scale_points"):
        key = (int(r["seed"]), r["method"], r["clock"], int(r["cap_ms"]))
        check(key not in grouped[r["instance"]], "duplicate snapshot")
        grouped[r["instance"]][key] = r
    check(
        len(graphs) == 359 and set(graphs) == set(grouped) == set(experiments),
        "all graphs",
    )
    used = set()
    results = defaultdict(dict)
    count = 0
    for label, meta in graphs.items():
        n, m = int(meta["vertices"]), int(meta["edges"])
        edge, rep = generate(meta, folder, base, match)
        scores = {}

        def lookup(k):
            if k not in scores:
                scores[k] = evaluate(masks[k], n, edge, rep is not None)
            used.add(k)
            return scores[k]

        data = grouped.pop(label)
        check(len(data) == 3 * 10 * 2 * 4, "complete snapshots")
        for s in SEEDS:
            for a in ALL:
                measurement = experiments[label][s, a.split("_")[0]]
                im = float(measurement["initial_ms"])
                prep = float(measurement["setup_ms"])
                elapsed = float(measurement["elapsed_ms"])
                proof = int(measurement["certified_within_limit"])
                check(
                    0 <= im < 25 and prep >= 0 and (proof or elapsed >= 2000),
                    "full time",
                )
                check(
                    not proof
                    or certificate_ok(
                        a,
                        elapsed,
                        measurement["optimum"],
                        data[s, a, "solver", 2000]["model_value"],
                    ),
                    "proof timing",
                )
                init = measurement["initial_key"]
                warm_model, warm_true, warm_good = lookup(init)
                for clock in CLOCKS:
                    prev = warm_model
                    offset = 0 if clock == "solver" else im + prep
                    for cap in TIMES:
                        x = data[s, a, clock, cap]
                        when = float(x["found_ms"])
                        key = x["decision_key"]
                        model, cut, sat = lookup(key)
                        need_times = (when == 0 and key == init) or (
                            when > 0
                            and when + offset <= cap + 1e-7
                            and model > warm_model
                        )
                        check(need_times, "late assignment")
                        check(
                            int(x["initial"]) == warm_true
                            and int(x["cut"]) == cut
                            and int(x["satisfied"]) == sat,
                            "external score",
                        )
                        check(
                            int(x["model_value"]) == model and model >= prev,
                            "model score",
                        )
                        prev = model
                        check(
                            int(x["proved_model"])
                            == int(proof and elapsed + offset <= cap),
                            "proof budget",
                        )
                        check(
                            x["repeated_optimum"] == ("" if rep is None else str(rep)),
                            "repeat",
                        )
                        check(
                            model <= int(data[s, a, "solver", cap]["model_value"]),
                            "inclusive clock",
                        )
                        if a.endswith("_sample"):
                            check(
                                model
                                <= int(
                                    data[s, a.split("_")[0], clock, cap]["model_value"]
                                ),
                                "sample dominance",
                            )
                        g = meta["source"], int(meta["copies"]), clock, cap
                        tick = results[g].setdefault(
                            (meta["template"], s),
                            dict(m=m, initial=warm_good, repeat=rep),
                        )
                        tick[a] = (sat, int(x["proved_model"]), int(when > 0))
                        count += 1
    check(used == set(masks), "unreferenced masks")
    check(count == 86160, "snapshot count")
    print(
        len(graphs),
        "graphs",
        sum(len(r) for r in experiments.values()),
        "solver runs",
        len(used),
        "unique masks",
        count,
        "checked scores",
    )
    return results


def summarize(source, result):
    records = {}
    for row in source.rows("scale_summary"):
        k = (row["source"], int(row["copies"]), row["clock"], int(row["cap_ms"]))
        records[k, row["method"]] = row
    tests = {}
    for group, rows in result.items():
        values = [rows[key] for key in sorted(rows)]
        m = np.asarray([x["m"] for x in values])
        starting = np.asarray([x["initial"] for x in values])
        score = {a: np.asarray([x[a][0] for x in values]) for a in ALL}
        score["start"] = starting
        for selection, key in ((GENERAL, "general_best"), (SPECIAL, "special_best")):
            score[key] = np.max(np.stack([score[a] for a in selection]), axis=0)
        if group[0] == "lift":
            score["repeat"] = np.asarray([x["repeat"] for x in values])
        for a, x in score.items():
            item = records.pop((group, a))
            delta = score["heat"] - x
            check(abs(100 * np.mean(x / m) - float(item["quality"])) < 1e-9, "quality")
            for cname, v in [
                ("heat_wins", delta > 0),
                ("heat_losses", delta < 0),
                ("draws", delta == 0),
                ("improved", x > starting),
            ]:
                check(sum(v) == int(item[cname]), "counts")
            if a in METHODS:
                for index, cname in [(1, "proved"), (2, "updated")]:
                    check(
                        sum(z[a][index] for z in values) == int(item[cname]), "events"
                    )
            if group[0] == "lift":
                check(
                    sum(x > score["repeat"]) == int(item["beat_repeat"]),
                    "copy threshold",
                )
                check(
                    abs(
                        float(item["with_repeat"])
                        - np.mean(np.maximum(x, score["repeat"]) / m) * 100
                    )
                    < 1e-9,
                    "copy floor",
                )
                if (
                    group[1] in (1, 512)
                    and group[2:] == ("solver", 2000)
                    and a in ("general_best", "special_best")
                ):
                    tests[a, group[1]] = (100 * delta / m).reshape(72, 3).mean(axis=1)
    check(not records and len(result) == 40, "all summaries")
    return tests


def test_statistics(source, tests):
    results = {x["contrast"]: x for x in source.rows("scale_contrasts")}
    check(len(results) == 4, "test count")
    ps = []
    for key, row in results.items():
        a = key.removesuffix("_change")
        d = tests[a, 512] - (tests[a, 1] if key != a else 0.0)
        check(
            int(row["positive"]) == sum(d > 1e-10)
            and int(row["negative"]) == sum(d < -1e-10)
            and int(row["tied"]) == sum(abs(d) <= 1e-10),
            "directions",
        )
        rng = np.random.default_rng(17)
        idx = rng.integers(72, size=(5000, 72))
        lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
        flips = rng.integers(2, size=(5000, 72))
        null = np.where(flips, d, -d).mean(axis=1)
        prob = (1 + np.sum(np.abs(null) >= abs(d.mean()) - 1e-12)) / 5001
        ps.append((prob, key))
        for f, stat in (("mean", d.mean()), ("lo", lo), ("hi", hi), ("p", prob)):
            check(abs(stat - float(row[f])) < 1e-9, "recomputed statistic")
    adjusted = 0.0
    for j, (prob, key) in enumerate(sorted(ps)):
        adjusted = max(adjusted, min(prob * (4 - j), 1.0))
        check(abs(float(results[key]["holm"]) - adjusted) < 1e-10, "Holm")
    print("40 groups and four paired contrasts verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument(
        "gset", type=Path, help="folder containing the 71 original files G1 to G81"
    )
    args = p.parse_args()
    src = Source(args.evidence)
    test_statistics(src, summarize(src, verify(src, args.gset)))
