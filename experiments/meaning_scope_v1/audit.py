"""Recompute scope results from the two releases without importing either generator."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np

from experiments.chain_test_v1.audit import read
from experiments.chain_witness_v1.audit import need, integrity
from qihc.experiment_runtime.paired_audit import recalculate, check_equal

PARENT = "e17a46ca29a3f30c19ae6e0199001102cfcf26fe8596c555b1d6388969096690"
LOCK = "4a0a1def1e0d7dfba959457f21f762a08b5f64dc1126bbb0f1da8ee49afd411a"
TAGS = ("qwen4", "llama", "base", "fresh")
METHODS = ("both", "direct", "only")
WORDS = (
    ("red", "blue"),
    ("east", "west"),
    ("high", "low"),
    ("hot", "cold"),
    ("black", "white"),
    ("up", "down"),
)
QUERIES = (
    "d11",
    "d10",
    "d01",
    "d00",
    "P1",
    "Q1",
    "P0",
    "Q0",
    "onlyP1",
    "onlyQ1",
    "onlyP0",
    "onlyQ0",
)
TESTS = [arm + "_" + tag for arm in METHODS[:2] for tag in TAGS] + [
    "late",
    "split",
    "adaptive",
]


def hashed(v):
    return sha256(
        json.dumps(v, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def parse(c):
    # Read each line's two setting and state sequences independently of the
    # implementation that filled the templates. All lines align in mention order.
    f, w, i, j, rev, s = c["settings"]
    rows = c["question"].splitlines()
    need(len(rows) == 2, "lines")
    a, b = WORDS[w]
    indices = []
    for g, first, text in zip("PQ", (i, j), rows[::-1] if rev else rows, strict=True):
        need(re.findall(r"\b[PQ]\b", text) == [g], "switch")
        positions = re.findall(r"\b(zero|one)\b", text)
        values = re.findall(rf"\b({a}|{b})\b", text)
        need(
            positions == [("zero", "one")[k] for k in (first, 1 - first)]
            and sorted(values) == sorted([a, b]),
            "both positions",
        )
        name = values[positions.index("one")]
        indices.append(sorted([a, b]).index(name))
    p, q = indices
    need((p ^ q) == c["truth"] and (p ^ int(a > b)) == s, "rule labels")
    return p, q


def validate_prompt(c, mode, row):
    k = mode.removeprefix("only")
    lines = c["question"].splitlines()
    if k != mode:
        lines = [l for l in lines if re.search(r"\b" + k[0] + r"\b", l)]
        need(len(lines) == 1, "only named rule")
    else:
        need(len(lines) == 2, "two rules")
    prompt = row["prompt"].splitlines()
    need(prompt[:-1] == lines, "context")
    ask = prompt[-1]
    g = re.findall(r"type ([PQ]) switch is set to (zero|one)", ask)
    word = {"0": "zero", "1": "one"}
    if k.startswith("d"):
        expect = [("P", word[k[1]]), ("Q", word[k[2]])]
        labels = ["same", "different"]
    else:
        expect = [(k[0], word[k[1]])]
        labels = sorted(WORDS[c["settings"][1]])
    need(g == expect and [row["left"], row["right"]] == labels, "question labels")


def query_panel(z, manifest, cs):
    src = json.loads(z.read("sources.json"))
    need(src["panel"] == LOCK and set(src["files"]) == set(TAGS), "provenance")
    queries = {}
    tables = {t: {} for t in TAGS}
    for r in read(z, "queries"):
        key = r["query"]
        need(
            key == hashed([r["prompt"], [r["left"], r["right"]]])
            and key not in queries,
            "prompt id",
        )
        queries[key] = r
        for tag in TAGS:
            h = r[tag + "_input"]
            v = [
                int(r[tag + "_length"]),
                float(r[tag + "_left"]),
                float(r[tag + "_right"]),
            ]
            need(
                h not in tables[tag]
                and len(h) == 64
                and 0 < v[0] < 1024
                and all(map(math.isfinite, v)),
                "scores",
            )
            tables[tag][h] = v
    lookup = {t: {} for t in TAGS}
    used = set()
    logits = {}
    for c, r in zip(cs, read(z, "prompts"), strict=True):
        idx = c["id"]
        need(r["id"] == idx and set(r) == set(QUERIES) | {"id"}, "order")
        rows = {k: queries[r[k]] for k in QUERIES}
        for k, v in rows.items():
            validate_prompt(c, k, v)
            if k.startswith("only"):
                need(
                    v["prompt"].splitlines()[-1]
                    == rows[k[4:]]["prompt"].splitlines()[-1],
                    "suffix",
                )
            used.add(r[k])
        for t in TAGS:
            links = lookup[t][idx] = {k: v[t + "_input"] for k, v in rows.items()}
            logits[idx, t] = {k: tables[t][h] for k, h in links.items()}
    need(len(queries) == len(used) == 52224, "all prompts")
    for tag, lane in zip(TAGS, ("76", "72", "71", "71"), strict=True):
        models = manifest["models"][lane]
        t = tables[tag]
        tab = {h: t[h] for h in sorted(t, key=lambda h: (t[h][0], h))}
        file = src["files"][tag]
        need(
            len(tab) == models["distinct"]
            and max(r[0] for r in tab.values()) == models["max_tokens"]
            and hashed(lookup[tag]) == models["lookup"]
            and file["protocol"]["tag"] == tag
            and file["protocol"]["lane"] == int(lane)
            and file["protocol"]["panel"] == LOCK
            and hashed({"lookup": lookup[tag], "table": tab}) == file["entries"],
            "reconstructed inference table",
        )
    return logits


def choose(vals, arm):
    def score(k):
        return vals[k][2] - vals[k][1]

    if arm == "direct":
        total = sum(vals[k][0] for k in QUERIES[:4])
        e = score("d11") - score("d10") + score("d00") - score("d01")
        return -1, -1, int(e > 0), total
    prefix = "only" if arm == "only" else ""

    def orient(g):
        return int(score(prefix + g + "1") - score(prefix + g + "0") > 0)

    p, q = orient("P"), orient("Q")
    total = sum(vals[prefix + k][0] for k in QUERIES[4:8])
    return p, q, int(p != q), total


def readers(z):
    sums = integrity(z)
    manifest = json.loads(z.read("manifest.json"))
    cfg = manifest["config"]
    need(
        sums["manifest.json"] == LOCK
        and sums["questions.json"] == manifest["questions"]
        and cfg["tests"] == TESTS
        and cfg["source"] == PARENT
        and cfg["stats"] == [162, 10000],
        "frozen protocol",
    )
    cs = json.loads(z.read("questions.json"))
    labels = {}
    for c, x in zip(cs, product(range(32), range(6), *([range(2)] * 5)), strict=True):
        need(tuple(c["settings"] + [c["truth"]]) == x and c["id"] not in labels, "grid")
        labels[c["id"]] = parse(c)
    need(
        all(l["pair"] == r["pair"] for l, r in zip(cs[::2], cs[1::2], strict=True))
        and len({c["pair"] for c in cs}) == 3072,
        "twins",
    )
    logits = query_panel(z, manifest, cs)
    predictions = {}
    for row in read(z, "decisions"):
        i, t, k = row["id"], row["tag"], row["arm"]
        key = (i, t, k)
        v = choose(logits[i, t], k)
        need(
            k in METHODS
            and key not in predictions
            and v == tuple(int(row[f]) for f in ("p", "q", "choice", "prompt"))
            and int(row["completion"]) == 4,
            "readout",
        )
        predictions[key] = v
    need(len(predictions) == 6144 * 12, "decision count")
    output, bits = {}, {}
    for tag, method in product(TAGS, METHODS):
        name = method + "_" + tag
        totals = Counter()
        local = {}
        seen = {}
        outcomes = []
        for c in cs:
            f, w, i, j, o, s = c["settings"]
            idx, truth = c["id"], c["truth"]
            a, b, y, length = predictions[idx, tag, method]
            p, q = labels[idx]
            totals["cost"] += length + 4
            totals["correct"] += int(y == truth)
            outcomes.append(y)
            if method == "direct":
                continue
            totals.update(
                {"p": int(p == a), "q": int(q == b), "joint": int((p, q) == (a, b))}
            )
            for letter, g, own, other in (
                ("p", a, s, s ^ truth),
                ("q", b, s ^ truth, s),
            ):
                k = (letter, f, w, i, j, o, own)
                if k in seen:
                    prev, val = seen[k]
                    need(prev != other, "changed other state")
                    totals["flip_" + letter] += 2 * int(val != g)
                else:
                    seen[k] = (other, g)
            if method == "only":
                zc = local.setdefault((f, w), Counter())
                zc["P"] += p == a
                zc["Q"] += q == b
                zc["R"] += y == truth
        if method == "only":
            need(
                len(local) == 192 and not (totals["flip_p"] + totals["flip_q"]),
                "isolated",
            )
            for cell in local.values():
                x, y = cell["P"] / 32, cell["Q"] / 32
                need(cell["R"] / 32 == x * y + (1 - x) * (1 - y), "product law")
        arr = np.array(outcomes).reshape((3072, 2))
        bits[name] = arr
        counts = Counter(map(tuple, arr))
        totals["cost"] /= 6144
        m = output[name] = dict(totals)
        m["counts"] = [counts[k] for k in product((0, 1), repeat=2)]
        m["ties"] = counts[0, 0] + counts[1, 1]
    return output, bits


def numeric(z):
    integrity(z)
    settings = json.loads(z.read("settings.json"))
    refs = json.loads(z.read("optima.json"))
    writer = (
        sum(
            int(r["prompt"]) + int(r["completion"])
            for r in read(z, "programs")
            if r["writer"] == "fresh"
        )
        / 1152
    )
    answers = {(r["graph"], int(r["seed"]), r["writer"]): r for r in read(z, "answers")}
    need(
        len(answers) == 1152 * 3 * 16 and len(settings) == len(refs) == 1152,
        "graph panel",
    )
    # Recount signed edges directly in the returned bit strings. For the
    # stronger control the maximum must precede the sum over graph-seeds.
    utilities = {
        k: np.zeros((2, 2))
        for k in ("early", "sft", "raw", "sample", "split", "late", "adaptive")
    }
    for key, g in settings.items():
        edges = np.array(g["edges"])
        idx = np.arange(len(edges))
        parity = np.isin(idx, g["mixed"])
        fields = [
            m + str(k)
            for m in ("early", "raw", "sample", "split0", "split1")
            for k in range(2)
        ]
        fields += ["late01", "late10", "sft0", "sft1"]
        packed = []
        for seed in range(259301, 259317):
            main = answers[key, seed, "fresh"]
            sft = answers[key, seed, "sft"]
            packed.append(
                [
                    int(
                        (
                            sft[f.replace("sft", "early")]
                            if f.startswith("sft")
                            else main[f]
                        )
                        or "-1"
                    )
                    for f in fields
                ]
            )
        x = np.asarray(packed, dtype=np.int64)
        need(x.max() < 1 << g["n"], "mask width")
        cut = ((x[:, :, None] >> edges[:, 0]) ^ (x[:, :, None] >> edges[:, 1])) & 1
        true_targets = [r[0] for r in refs[key]]
        hits = {}
        for t in range(2):
            score = (cut ^ (parity * t)).sum(2)
            yes = (score == true_targets[t]) & (x >= 0)
            need((score[x >= 0] <= true_targets[t]).all(), "bounds")
            for col, k in enumerate(fields):
                hits[t, k] = yes[:, col].astype(int)
        for a, b in product((0, 1), repeat=2):
            k = (a, b)

            def select(stem):
                return hits[0, stem + str(a)] + hits[1, stem + str(b)]

            for m in ("early", "sft", "raw", "sample"):
                utilities[m][k] += select(m).sum()
            utilities["split"][k] += (
                select("split0").sum() + select("split1").sum()
            ) * 0.5
            left = hits[0, ("early0", "late01")[a]] + hits[1, ("early0", "late01")[b]]
            right = hits[0, ("late10", "early1")[a]] + hits[1, ("late10", "early1")[b]]
            utilities["late"][k] += left.sum()
            utilities["adaptive"][k] += sum(map(max, left, right))
    return writer, utilities


def statistics(reader, bits, writer, utility):
    vals = {}
    for k in [*bits, "raw", "sample", "sft", "split", "late", "adaptive"]:
        mat = utility["early" if k in bits else k]
        vals[k] = np.array(
            [mat[a, b] for a, b in bits.get(k, bits["only_fresh"])]
        ).reshape(32, 96)
    diffs = {}
    for k in TESTS:
        left = (
            "only_fresh"
            if k in ("late", "split", "adaptive")
            else k.replace("direct", "only").replace("both", "only")
        )
        # Twice the count clears the schedule average. Multiplication by
        # three cancels the odd factor in 96 when forming template means.
        diffs[k] = 6 * (vals[left] - vals[k])
    tests = recalculate(diffs, {0: list(range(32))}, 162)
    omitted = {}
    for k, t in tests.items():
        t["ci"] *= 100 / (6 * 36864)
        t["delta"] *= 100 / (6 * 36864)
        leave = [
            np.delete(diffs[k], i, axis=0).mean() * 100 / (6 * 36864) for i in range(32)
        ]
        omitted[k] = [min(leave), max(leave)]
    totals = {k: u.sum() for k, u in vals.items()}
    return dict(
        styles=32,
        pairs=3072,
        requests=6144,
        graphs=1152,
        seeds=16,
        denominator=113246208,
        writer=writer,
        reader=reader,
        totals=totals,
        percent={k: u.mean() * 100 / 36864 for k, u in vals.items()},
        utility=utility,
        tests=tests,
        without_one_style=omitted,
        tokens={k: writer + m["cost"] for k, m in reader.items()},
    )


def audit(replication, scope):
    need(
        sha256(replication.read_bytes()).hexdigest() == PARENT, "frozen graph decisions"
    )
    with ZipFile(replication) as z, ZipFile(scope) as w:
        r, bits = readers(w)
        cost, util = numeric(z)
        check_equal(
            statistics(r, bits, cost, util), json.loads(w.read("summary.json")), "scope"
        )
        print("VERIFIED", 6144, 52224 * 4, 3072, 1152 * 16, 113246208, len(TESTS))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("replication", type=Path)
    p.add_argument("scope", type=Path)
    a = p.parse_args()
    audit(a.replication, a.scope)
