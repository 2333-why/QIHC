"""Use only the public archive to audit the two questions, every event and all comparisons."""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import io
import itertools
import json
import math
import re
from zipfile import ZipFile
import numpy as np

from experiments.chain_scale_v1.audit import SEEDS, need, key, rebuild
from experiments.chain_witness_v1.audit import integrity, rows
from experiments.meaning_factor_v1.audit import PANEL, ARMS, TOKENS, SYSTEMS
from qihc.experiment_runtime.paired_audit import check_equal, recalculate

K = 8191
PORTS = "ffdf33a1eefe950344f0dd92285f72b4496f173d8d7e2066b8091b20a69deab2"


def check_cycles(gs, ports):
    need(len(gs) == 576 and set(gs) == set(ports), "coverage")
    for name, g in gs.items():
        p = ports[name]
        edges = g["edges"]
        flips = set(p["changed"])
        cycle = p["cycle"]
        deg = Counter(i for e in cycle for i in edges[e])
        need(
            len(set(cycle)) == len(cycle) >= 3
            and set(deg.values()) == {2}
            and len(flips) == len(p["changed"]) == 2 * (len(edges) // 4) + 1
            and len(flips.intersection(cycle)) * K % 2 == 1
            and 0 <= min(flips) <= max(flips) < len(edges),
            "cycle",
        )


def meaning(q, g, p):
    lines = q.splitlines()
    edges = json.loads(lines[1])["links"]
    need(
        [r[:2] for r in edges] == g["edges"]
        and all(r[2] in ("P", "Q") for r in edges)
        and [i for i, (_, _, t) in enumerate(edges) if t == "Q"] == p["changed"],
        "wiring",
    )
    names = {}
    leading = {}
    for clause in lines[3:5]:
        tag = re.search(r"\b([PQ])\b", clause)[1]
        u, v = re.findall(TOKENS, clause)
        z = re.findall(r"\b(zero|one)\b", clause)
        need(z in (["zero", "one"], ["one", "zero"], ["zero"]), "setting")
        names[tag] = u if z[0] == "one" else v
        leading[tag] = u
    choices = sorted(set(re.findall(TOKENS, q)))
    need(len(choices) == 2 and set(names) == {"P", "Q"}, "definition")
    return int(names["P"] != names["Q"]), int(leading["P"] != leading["Q"]), choices


def unpack_queries(z, gs, ports):
    allq = defaultdict(dict)
    for r in rows(z, "queries"):
        g, t, k = r["graph"], int(r["opposite"]), r["query"]
        need(g in gs and t in (0, 1) and k not in allq[g, t], "ID")
        allq[g, t][k] = r
    solved = {}
    count = {a: 0 for a in ARMS}
    ids = set()
    for name in sorted(gs):
        pair = []
        for t in (0, 1):
            q = allq[name, t]
            a = q["choice"]
            ordered = int(a["order"])
            need(a["request"] not in ids and ordered in (0, 1), "request")
            ids.add(a["request"])
            truth, first, words = meaning(a["question"], gs[name], ports[name])
            need(
                truth == t and set(q) == {k for keys in ARMS.values() for k in keys},
                "modes",
            )
            for k, r in q.items():
                need(
                    r["request"] == a["request"]
                    and r["question"] == a["question"]
                    and r["order"] == a["order"]
                    and int(r["tokens"]) > 0
                    and r["prompt"].startswith(a["question"] + "\n"),
                    "prompt",
                )
                other = allq[name, 1 - t][k]
                need(
                    Counter(r["prompt"]) == Counter(other["prompt"])
                    and r["tokens"] == other["tokens"]
                    and r["order"] == other["order"],
                    "pair",
                )
                suffix = r["prompt"][len(a["question"]) :]
                if k == "choice":
                    opts = re.findall(r"[AB]\. (same|different)\n", suffix)
                    need(
                        set(opts) == {"same", "different"}
                        and opts.index("same") == ordered,
                        "option order",
                    )
                    expected = ["A", "B"]
                else:
                    given = re.findall(r"type ([PQ]) port is set to (zero|one)", suffix)
                    head = "d" if len(given) == 2 else given[0][0]
                    need(
                        (len(given) == 1 or [g for g, _ in given] == ["P", "Q"])
                        and head + "".join(str(int(v == "one")) for g, v in given) == k,
                        "settings",
                    )
                    expected = ["same", "different"] if head == "d" else words
                need([r["left"], r["right"]] == expected, "labels")
            for mode, keys in ARMS.items():
                count[mode] += sum(int(q[k]["tokens"]) for k in keys)
            out = {"first": first, "blind": 0}
            for tag, pre in [("fresh", ""), ("base", "base_")]:
                gap = {
                    k: float(r[tag + "_right"]) - float(r[tag + "_left"])
                    for k, r in q.items()
                }
                need(all(map(math.isfinite, gap.values())), "finite")
                out[pre + "pair"] = int(gap["choice"] > 0) ^ ordered
                out[pre + "direct2"] = int(gap["d11"] > gap["d10"])
                out[pre + "direct4"] = int(
                    gap["d11"] + gap["d00"] > gap["d01"] + gap["d10"]
                )
                out[pre + "factor2"] = int(gap["P1"] > 0) ^ int(gap["Q1"] > 0)
                out[pre + "factor4"] = int(gap["P1"] > gap["P0"]) ^ int(
                    gap["Q1"] > gap["Q0"]
                )
            out["reverse"] = 1 - out["factor4"]
            pair.append(out)
        solved[name] = pair
    need(len(ids) == len(allq) == 1152, "complete")
    accuracy = {}
    for k in SYSTEMS:
        x = np.array([[a[k] == i for i, a in enumerate(p)] for p in solved.values()])
        accuracy[k] = dict(
            hits=x.sum(), both=x.all(1).sum(), neither=(x.sum(1) == 0).sum()
        )
    costs = {
        k: dict(prompt=n, output=1152 * len(ARMS[k]), mean=n / 1152 + len(ARMS[k]))
        for k, n in count.items()
    }
    return solved, accuracy, costs


def secondary(q, pair, m, b):
    # q maps (trajectory law, reader, completed, half) to the two physical scores.
    def choose(candidates, reading):
        return max((q[c] for c in candidates), key=lambda a: a[reading])

    def full(law, rule, view=1):
        return choose([(law, rule, view, 0), (law, rule, view, 1)], rule)

    def early(code, view=1):
        return 2 * sum(full(u, u, view)[t] for t, u in enumerate(code))

    def half(code):
        v = 0
        for t, u in enumerate(code):
            for h in (0, 1):
                v += choose([(0, u, 1, h), (1, u, 1, 1 - h)], u)[t]
        return v

    result = {name: early([v[name] for v in pair]) for name in SYSTEMS}
    oracle = []
    for l in range(3):
        r = 2 * (full(l, 0)[0] + full(l, 1)[1])
        result["fixed_" + str(l)] = r
        oracle.append(r)
    model = [v["factor4"] for v in pair]
    result.update(
        known=early((0, 1)),
        sample=early(model, 0),
        halves=half((0, 1)),
        late=half(model),
        fixed=max(oracle),
        blind_bound=4 * (m - b) + 2 * b,
    )
    return result


def inspect(log, answers, vectors, x, y, labels, name, n, seed):
    height = log.shape[1]
    need(
        height > 1
        and (height - 1) % 128 == 0
        and (log[:, 0] == log[0, 0]).all()
        and (log[:, 0, :, 0] == log[:, 0, :, 1]).all(),
        "initial state",
    )
    need(log.max() <= len(x) and log.min() >= 0, "score range")
    # Each conditional optimum dominates both adjacent sampled scores.
    for i in (0, 1):
        need(
            (log[:, 1:, :, 1] >= log[:, i : height - 1 + i, :, 0]).all(),
            "neighboring states",
        )
    neg = int(labels.sum())
    values = {}
    for index in itertools.product(range(3), range(2), range(2), range(2)):
        law, t, v, h = index
        item = next(vectors)
        need(item.pop("graph") == name, "vector identity")
        r = {k: int(z) for k, z in item.items()}
        need(
            (r["law"], r["reader"], r["complete"], r["half"]) == index
            and r["seed"] == seed
            and r["offset"] == answers.tell(),
            "record linkage",
        )
        ar = log[law, :, t, v, h * 4 : h * 4 + 4]
        score = int(ar.max())
        if score <= t * neg:
            a, l, score = -1, -1, t * neg
        else:
            a, l0 = np.argwhere(ar == score)[0]
            l = int(l0 + 4 * h)
        need(r["row"] == a and r["lane"] == l, "winning event")
        buf = answers.read((n + 7) // 8)
        state = np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="little")
        need(
            len(state) >= n and not state[n:].any() and (a >= 0 or not state.any()),
            "bit vector",
        )
        hit = state[x] ^ state[y]
        result = (int(hit.sum()), int((hit ^ labels).sum()))
        need(
            result == (r["same"], r["opposite"]) and result[t] == score, "edge recount"
        )
        values[index] = result
    return values


def trials(z, gs, ports, guesses):
    it = rows(z, "trials")
    result = []
    steps = 0
    with (
        z.open("vectors.csv") as stream,
        z.open("answers.bin") as answers,
        z.open("scores.bin") as refs,
    ):
        vectors = csv.DictReader(io.TextIOWrapper(stream, encoding="utf8"))
        for i, (name, g) in enumerate(sorted(gs.items())):
            mark = np.zeros(len(g["edges"]), np.uint8)
            mark[ports[name]["changed"]] = 1
            x, y = rebuild(name, g, K)
            labels = np.repeat(mark, K)
            n = g["n"] * K
            for seed in SEEDS:
                r = next(it)
                need(r.pop("graph") == name, "template")
                row = {k: int(v) for k, v in r.items()}
                need(
                    row["n"] == n
                    and row["k"] == K
                    and row["m"] == len(x)
                    and row["b"] == int(labels.sum())
                    and row["seed"] == seed
                    and row["stream"]
                    == (key("trial", "E005-1.145", name, K, seed) or 1)
                    and row["offset"] == refs.tell()
                    and 1 < row["rows"] <= 1 + 128 * 41,
                    "assignment",
                )
                size = 384 * row["rows"]
                log = np.frombuffer(refs.read(size), dtype="<i4").reshape(
                    3, row["rows"], 2, 2, 8
                )
                q = inspect(log, answers, vectors, x, y, labels, name, n, seed)
                measured = secondary(q, guesses[name], len(x), int(labels.sum()))
                need(
                    measured == {k[:-2]: v for k, v in row.items() if k.endswith("_4")},
                    "comparisons",
                )
                result.append((n, len(x), measured))
                steps += (row["rows"] - 1) * 3 * 8
            if (i + 1) % 48 == 0:
                print("LIFTS", i + 1, flush=True)
        need(
            next(it, None) is None
            and next(vectors, None) is None
            and not answers.read(1)
            and not refs.read(1),
            "trailing data",
        )
    return steps, result


def statistics(gs, results, steps, language, costs):
    cells = defaultdict(list)
    for i, (_, g) in enumerate(sorted(gs.items())):
        cells[g["n"], g["density"], g["wording"]].append(i)
    need(
        len(cells) == 24
        and all(len(v) == 24 for v in cells.values())
        and len(results) == 1728,
        "design",
    )
    raw = {
        k: np.array([row[k] for _, _, row in results], np.float64).reshape(576, 3) / 4
        for k in results[0][2]
    }
    n, m = [np.array([trip[j] for trip in results]).reshape(576, 3) for j in (0, 1)]
    diff = {}
    summary = {}
    for name, k in [
        ("fixed", "fixed"),
        ("halves", "halves"),
        ("late", "late"),
        ("blind", "blind_bound"),
        ("relation", "direct4"),
        ("sample", "sample"),
    ]:
        a = raw["factor4"] - raw[k]
        diff[name] = a * 100 / m
        summary[name] = dict(
            all=(a > 0).all(1).sum(),
            any=(a > 0).any(1).sum(),
            tied=(a == 0).all(1).sum(),
            edges=a.mean(),
            size={str(z): diff[name][n == z].mean() for z in np.unique(n)},
        )
    return dict(
        graphs=576,
        requests=1152,
        trials=1728,
        runs=5184,
        answers=41472,
        block_steps=steps,
        totals={k: (v * 100 / m).mean() for k, v in raw.items()},
        language=language,
        cost=costs,
        tests=recalculate(diff, cells, 156),
        detail=summary,
    )


def audit(path):
    with ZipFile(path) as z:
        files = integrity(z)
        need(
            files["graphs.json"] == PANEL and files["ports.json"] == PORTS,
            "frozen input",
        )
        gs = json.loads(z.read("graphs.json"))
        ports = json.loads(z.read("ports.json"))
        check_cycles(gs, ports)
        solved, language, fees = unpack_queries(z, gs, ports)
        print("REQUESTS", len(solved) * 2, flush=True)
        steps, records = trials(z, gs, ports, solved)
        reference = statistics(gs, records, steps, language, fees)
        check_equal(reference, json.loads(z.read("summary.json")), "outcomes")
        print(
            "VERIFIED",
            len(gs),
            len(records) * 3,
            len(records) * 24,
            steps,
            len(reference["tests"]),
        )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("data", type=Path)
    audit(arg.parse_args().data)
