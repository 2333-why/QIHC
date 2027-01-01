"""Re-evaluate the public decisions by edge counting and a literal wording cross."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from experiments.chain_test_v1.audit import (
    read,
    fields,
    incidence,
    corrected,
    payload_of,
    cut,
)
from experiments.meaning_joint_v1.audit import best, instructions, integrity, need, sha
from qihc.experiment_runtime.paired_audit import check_equal, recalculate

TAGS = ("fresh", "sft", "compiler")
KEYS = (
    "raw0",
    "raw1",
    "early0",
    "early1",
    "sample0",
    "sample1",
    "late01",
    "late10",
    "split00",
    "split01",
    "split10",
    "split11",
)
TESTS = ("sft", "raw", "sample", "direct4", "late", "adaptive")
SEEDS = range(259301, 259317)
NUM = 1152


def certify(gs, certificates):
    strata = defaultdict(list)
    signatures = set()
    for idx, (key, g) in enumerate(sorted(gs.items())):
        n, e, m = g["n"], g["edges"], set(g["mixed"])
        need(
            key == "p%04d" % idx
            and n in (15, 21, 27)
            and g["density"] in (0, 1)
            and g["wording"] in range(4)
            and len(e) == (5 * n // 3 if g["density"] else n)
            and len(e) == len(set(map(tuple, e)))
            and all(0 <= i < j < n for i, j in e)
            and payload_of(g["question"])["undirected edges"] == e,
            "question",
        )
        signatures.add((n, tuple(map(tuple, e))))
        strata[n, g["density"], g["wording"]].append(idx)
        cycle = set(g["cycle"])
        need(
            m <= set(range(len(e)))
            and len(m) == len(g["mixed"]) == 2 * (len(e) // 4) + 1
            and len(cycle & m) % 2 == 1
            and set(Counter(v for j in cycle for v in e[j]).values()) == {2},
            "cycle",
        )
        for t, neg in enumerate((set(), m)):
            v, x = certificates[key][t]
            need(
                0 <= x < 2**n
                and best(n, e, neg)
                == v
                == cut(x, e) + len(neg) - 2 * cut(x, [e[j] for j in neg]),
                "exact signed maximum",
            )
    need(
        len(signatures) == len(gs) == NUM
        and len(strata) == 24
        and all(len(l) == 48 for l in strata.values()),
        "balanced sample",
    )
    return strata


def qualify(g, r):
    n = g["n"]
    col = incidence("MAXCUT", n, payload_of(g["question"]))
    m = fields(json.loads(r["program"]))
    ok = bool(
        m
        and m[0] == col[0]
        and not m[4]
        and not m[5]
        and len([v for v in m[3] if v[0] != v[1] and v[2]]) < n * (n - 1) // 2
    )
    need(int(r["usable"]) == ok and int(r["parsed"]) == (m is not None), "contract")
    if r["writer"] == "compiler":
        need(m == col and int(r["prompt"]) == int(r["completion"]) == 0, "compiler")
    else:
        need(int(r["prompt"]) > 0 and 0 < int(r["completion"]) <= 4096, "token counts")
    if ok:
        need(corrected(g["question"], m)[0] == r["kind"], "projected")
    matches = False
    if ok and len(m[3]) == len(g["edges"]):
        weights = {(i, j): w for i, j, w in m[3]}
        matches = (
            set(weights) == set(map(tuple, g["edges"]))
            and len(set(weights.values())) == 1
            and (next(iter(weights.values())) * (1 if m[1] == "min" else -1) > 0)
        )
    need(int(r["interactions"]) == matches, "signed interactions")
    return ok


def records(z, gs, proof):
    writers = {}
    totals = {k: Counter() for k in TAGS}
    for r in read(z, "programs"):
        k, t = r["graph"], r["writer"]
        need(t in TAGS and (k, t) not in writers, "unique program")
        writers[k, t] = qualify(gs[k], r)
        for f in ("prompt", "completion", "parsed", "usable", "interactions"):
            totals[t][f] += int(r[f])
    need(len(writers) == NUM * 3, "program coverage")
    matrices = {t: {f: np.zeros((NUM, 16, 2), np.int8) for f in KEYS} for t in TAGS}
    seen = set()
    for r in read(z, "answers"):
        k, t, s = r["graph"], r["writer"], int(r["seed"])
        need(s in SEEDS and (k, t, s) not in seen, "unique answer")
        seen.add((k, t, s))
        g = gs[k]
        if not writers[k, t]:
            need(
                not any(r[f] for f in KEYS)
                and not any(r["draws" + str(i)] for i in range(4)),
                "unusable",
            )
            continue
        edge = g["edges"]
        flip = [edge[j] for j in g["mixed"]]
        for f in KEYS:
            x = int(r[f])
            a = cut(x, edge)
            b = a + len(flip) - 2 * cut(x, flip)
            left, right = proof[k]
            need(0 <= x < 1 << g["n"] and a <= left[0] and b <= right[0], "cut value")
            matrices[t][f][int(k[1:]), s - SEEDS.start] = (a == left[0], b == right[0])
    need(len(seen) == NUM * 3 * 16, "run count")
    return matrices, totals


def expand(q, bits):
    # Average only after comparing the pair of answers on each graph and seed.
    size = next(iter(q["fresh"].values())).shape[0]
    acc = {}
    for i in range(0, size, 12):
        sl = slice(i, i + 12)

        def pick(a, b, who="fresh", how="factor4"):
            v = q[who]
            if how is None:
                return np.repeat(
                    (v[a][sl, :, 0] + v[b][sl, :, 1])[:, :, None], 576, axis=2
                )
            return sum(
                np.where(bits[how][z], v[b][sl, :, z, None], v[a][sl, :, z, None])
                for z in range(2)
            )

        selected = {
            ("full" if t == "fresh" else t): pick("early0", "early1", t) for t in TAGS
        }
        u, v = pick("early0", "late01"), pick("late10", "early1")
        selected.update(
            raw=pick("raw0", "raw1"),
            sample=pick("sample0", "sample1"),
            direct4=pick("early0", "early1", how="direct4"),
            factor2=pick("early0", "early1", how="factor2"),
            late=u,
            adaptive=np.maximum(u, v),
            known=pick("early0", "early1", how=None),
            known_compiler=pick("early0", "early1", "compiler", None),
            split=(pick("split00", "split01") + pick("split10", "split11")) / 2,
        )
        for k, v in selected.items():
            acc.setdefault(k, []).append(v.reshape(-1, 16, 24, 24).sum(3))
    return {k: np.concatenate(v) for k, v in acc.items()}


def statistics(tab, strata, arr, cost, usage):
    all_count = NUM * 16 * 1152
    nums = {k: v.sum() for k, v in tab.items()}
    diff = {k: tab["full"] - tab[k] for k in TESTS}
    tests = recalculate({k: v.sum(2) for k, v in diff.items()}, strata, 159)
    spans = {}
    for k, v in diff.items():
        tests[k]["delta"] *= 100 / 1152
        tests[k]["ci"] *= 100 / 1152
        rates = v.mean((0, 1)) * 100 / 48
        spans[k] = [(rates.sum() - rates.max()) / 23, (rates.sum() - rates.min()) / 23]
    counts = {
        m: np.bincount(bits[0] * 2 + bits[1], minlength=4).reshape(2, 2)
        for m, bits in arr.items()
    }
    total = (usage["fresh"]["prompt"] + usage["fresh"]["completion"]) / NUM + cost[
        "factor4"
    ]
    return dict(
        graphs=NUM,
        pairs=576,
        seeds=16,
        denominator=all_count,
        totals=nums,
        percent={k: 100 * v / all_count for k, v in nums.items()},
        tests=tests,
        without_one_style=spans,
        drafts=usage,
        reader=cost,
        tokens=total,
        counts=counts,
    )


def audit(words, results):
    with ZipFile(words) as w, ZipFile(results) as z:
        integrity(z)
        need(
            json.loads(z.read("parents.json")) == {"pbit_words.zip": sha(words)},
            "parent",
        )
        arr, cost = instructions(w)
        gs = json.loads(z.read("settings.json"))
        proof = json.loads(z.read("optima.json"))
        strata = certify(gs, proof)
        tensors, usage = records(z, gs, proof)
        tab = expand(tensors, arr)
        check_equal(
            statistics(tab, strata, arr, cost, usage),
            json.loads(z.read("summary.json")),
            "holdout",
        )
        print("VERIFIED", NUM, 2 * NUM, NUM * 3 * 16, NUM * 16 * 1152, len(TESTS))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("words", type=Path)
    p.add_argument("replication", type=Path)
    a = p.parse_args()
    audit(a.words, a.replication)
