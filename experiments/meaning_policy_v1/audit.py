"""Release-only verification using the actual input IDs and the stored masks."""

import argparse
from collections import Counter
import gzip
import json
from itertools import product
from pathlib import Path
import math
import re
from zipfile import ZipFile
import numpy as np

from experiments.meaning_scope_v1.audit import (
    TAGS,
    PARENT,
    hashed,
    numeric,
    integrity,
    read,
    need,
    check_equal,
    recalculate,
)
from experiments.meaning_replication_v1 import audit as rep
from experiments.meaning_scope_v1 import crossed as cx

PANEL = "f0e493018c4543047de96d50adcb8d6be194a6cef7530e62df8b4b391e0ef641"
MODES = ("state1", "state0", "full_yes", "full_no", "rule_yes", "rule_no")
TESTS = [p + "_" + t for p in ("rule", "full") for t in TAGS] + [
    "late",
    "split",
    "adaptive",
]


def verify_grams(a, b):
    need(a != b and len(a) == len(b), "distinct equal lengths")
    for n in (1, 2, 3, 4):

        def sequences(l):
            return sorted(tuple(l[i : i + n]) for i in range(len(l) - n + 1))

        need(sequences(a) == sequences(b), "changed short phrases")


def literal(c, names):
    f, w, i, o, y, g = c["settings"]
    lines = c["tables"].rstrip(".").split(". ")
    out = {}
    for line in lines:
        words = line.split()
        need(
            len(words) == 10
            and words[0] == "Plan"
            and words[2:5] == ["maps", "zero", "to"]
            and words[6:9] == ["and", "one", "to"],
            "table fields",
        )
        need(sorted([words[5], words[9]]) == sorted(names), "mapping")
        out[words[1]] = words[9]
    need(out == {"A": names[i], "B": names[1 - i]}, "parsed outputs")
    items = re.findall(
        r"Plan ([AB]) has the following note on file\. (.*?) End of this note\.",
        c["notice"],
    )
    need(
        len(items) == 2 and [v[0] for v in items] == list("AB"[:: 1 - 2 * o]),
        "note order",
    )
    return out, dict(items)


def validate_bank(cs, config):
    good, bad = {}, {}
    keys = set()
    table = {}
    for c in cs:
        f, w, i, o, y, g = c["settings"]
        labels = config["words"][w]
        out, notes = literal(c, labels)
        key = f, g
        need(
            good.setdefault(key, notes["AB"[y]]) == notes["AB"[y]]
            and bad.setdefault(key, notes["AB"[1 - y]]) == notes["AB"[1 - y]],
            "consistent truth",
        )
        table[c["id"]] = out
        keys.add(tuple(c["settings"]))
    need(
        len(cs) == len(keys) == len(table) == 3072
        and len(set(good.values()) | set(bad.values())) == 128,
        "wordings",
    )
    return table


def check_prompt(c, k, query, values):
    text = query["prompt"]
    full = " ".join((c["header"], c["tables"], c["notice"]))
    brief = c["header"] + " " + c["notice"]
    labels = (query["left"], query["right"])
    if k.startswith("state"):
        setting = ("zero", "one")[int(k[-1])]
        need(
            text.startswith(full + "\n")
            and f"is set to {setting}." in text
            and list(labels) == sorted(values),
            "state prompt",
        )
    else:
        start = brief if k.startswith("rule") else full
        need(
            text.startswith(start + " Which plan should the operator ")
            and labels == ("A", "B")
            and ("operator not use" in text) == k.endswith("no"),
            "selection prompt",
        )
        if k.startswith("rule"):
            need(c["tables"] not in text, "irrelevant tables")


def tokens(z, meta, cs, table):
    src = json.loads(z.read("sources.json"))
    need(src["panel"] == PANEL and set(src["files"]) == set(TAGS), "models")
    data = json.loads(gzip.decompress(z.read("tokens.json.gz")))
    lanes = dict(zip(TAGS, ("76", "72", "71", "71")))
    calls = {t: {} for t in TAGS}
    lookup = {t: {c["id"]: {} for c in cs} for t in TAGS}
    for r, (c, k) in zip(read(z, "queries"), product(cs, MODES), strict=True):
        idx = c["id"]
        need(k == r["query"] and idx == r["id"], "question ordering")
        check_prompt(c, k, r, table[idx].values())
        for tag, lane in lanes.items():
            v, tab = data[lane]
            h = r[tag + "_input"]
            n, x, y = (
                int(r[tag + "_tokens"]),
                float(r[tag + "_left"]),
                float(r[tag + "_right"]),
            )
            ids, labels = tab[h]
            need(
                0 < n == len(ids) < 1024
                and labels == [v[r["left"]], v[r["right"]]]
                and all(map(math.isfinite, (x, y))),
                "tokens and response",
            )
            need(calls[tag].setdefault(h, [n, x, y]) == [n, x, y], "repeat")
            lookup[tag][idx][k] = h
    for tag, lane in lanes.items():
        val = meta["models"][lane]
        v, tab = data[lane]
        links = lookup[tag]
        obs = {h: calls[tag][h] for h in sorted(calls[tag])}
        spec = src["files"][tag]
        need(
            spec["spec"]["tag"] == tag
            and spec["spec"]["lane"] == int(lane)
            and spec["spec"]["panel"] == PANEL
            and hashed(dict(lookup=links, table=obs)) == spec["entries"],
            "response source",
        )
        need(
            v == val["vocab"]
            and hashed(links) == val["lookup"]
            and set(tab) == set(obs)
            and val["distinct"] == len(tab) == 12800
            and hashed([v, links, tab]) == val["encoded"],
            "frozen IDs",
        )
        if tag == "fresh":
            need(links == lookup["base"], "same tokenizer")
            continue
        for h, row in tab.items():
            need(hashed(row[0]) == h, "input identifier")
        for a, b in zip(cs[::2], cs[1::2], strict=True):
            need(
                a["settings"][4] == 0
                and b["settings"][4] == 1
                and a["tables"] == b["tables"]
                and a["header"] == b["header"],
                "twins",
            )
            for k in MODES:
                verify_grams(tab[links[a["id"]][k]][0], tab[links[b["id"]][k]][0])
    return lookup, calls


def judgments(z, cs, table, lookups, calls):
    choices = {}
    for row in read(z, "decisions"):
        i, t, k = row["id"], row["tag"], row["arm"]
        need(
            k in ("full", "rule", "short", "state") and (i, t, k) not in choices,
            "method",
        )

        def gap(m):
            _, x, y = calls[t][lookups[t][i][m]]
            return y - x

        if k == "state":
            q = MODES[:2]
            plan = -1
            word = sorted(table[i].values())[int(gap(q[0]) - gap(q[1]) > 0)]
        else:
            q = (
                MODES[2:4]
                if k == "full"
                else (MODES[4:5] if k == "short" else MODES[4:])
            )
            plan = int(gap(q[0]) - (gap(q[1]) if len(q) > 1 else 0) > 0)
            word = table[i]["AB"[plan]]
        prompt = sum(calls[t][lookups[t][i][m]][0] for m in q)
        need(
            (word, plan, prompt, len(q))
            == (
                row["state_at_one"],
                int(row["plan"]),
                int(row["prompt"]),
                int(row["completion"]),
            ),
            "local decision",
        )
        choices[i, t, k] = word, prompt, len(q)
    need(len(choices) == len(cs) * 16, "all decisions")
    return choices


def assembly(z, cs, table, choices):
    facts = {c["id"]: c["settings"] for c in cs}
    states = {i: table[i]["AB"[v[4]]] for i, v in facts.items()}
    requests = {}
    for r in read(z, "requests"):
        pair = int(r["pair"])
        l, u = r["p"], r["q"]
        t = int(states[l] != states[u])
        need(
            t == int(r["truth"])
            and (pair, t) not in requests
            and facts[l][:2] == facts[u][:2]
            and facts[l][-1] == 0
            and facts[u][-1] == 1
            and pair // 192 == int(r["style"]) == facts[l][0],
            "true direction",
        )
        requests[pair, t] = (l, u)
    need(
        len(requests) == len(set(requests.values())) == 12288
        and Counter(i for pair in requests.values() for i in pair)
        == dict.fromkeys(facts, 8),
        "complete crossing",
    )
    bits, reader = {}, {}
    for t, k in product(TAGS, ("full", "rule", "short", "state")):
        name = k + "_" + t
        b = bits[name] = np.zeros((6144, 2), int)
        obs = Counter({"p": 0, "q": 0, "correct": 0})
        for (i, j), (p, q) in requests.items():
            a, ap, ac = choices[p, t, k]
            c, cp, cc = choices[q, t, k]
            b[i, j] = int(a != c)
            obs["p"] += int(a == states[p])
            obs["q"] += int(c == states[q])
            obs["correct"] += int((a != c) == bool(j))
            obs["prompt"] += ap + cp
            obs["completion"] += ac + cc
        m = reader[name] = dict(obs)
        m["cost"] = (m["prompt"] + m["completion"]) / 12288
        freq = Counter(map(tuple, b))
        m["patterns"] = [freq[v] for v in product((0, 1), repeat=2)]
    return bits, reader


def verify_counts(bits, reader, z):
    writer, mats = numeric(z)
    graph = json.loads(z.read("settings.json"))
    proof = json.loads(z.read("optima.json"))
    strata = rep.certify(graph, proof)
    h, _ = rep.records(z, graph, proof)
    by_graph = cx.scores(h)
    totals, blocks = {}, {}
    for key in [*bits, "sft", "raw", "sample", "late", "split", "adaptive"]:
        actions = bits.get(key, bits["rule_fresh"])
        mat = "early" if key in bits else key
        totals[key] = np.array([mats[mat][a, b] for a, b in actions]).reshape(32, 192)
        # Use explicit requests rather than four-bin weighting.
        cols = []
        for group in actions.reshape(32, 192, 2):
            col = by_graph[mat][:, 2 * group[:, 0] + group[:, 1]]
            cols.append(col.mean(1) * 100 / 32)
        blocks[key] = np.stack(cols, axis=1)
    tests, extra = {}, {}
    for k in TESTS:
        if k in bits:
            i, j = k, "state_" + k.split("_")[1]
        else:
            i, j = "rule_fresh", k
        tests[k] = (totals[i] - totals[j]) * 6
        extra[k] = blocks[i] - blocks[j]
    effects = recalculate(tests, {0: range(32)}, 163)
    for name, result in effects.items():
        for k in ("ci", "delta"):
            result[k] *= 100 / (6 * 2 * 1152 * 16)
    changes = cx.summaries(extra, strata, effects)
    return dict(
        styles=32,
        pairs=6144,
        requests=12288,
        local=3072,
        graphs=1152,
        seeds=16,
        denominator=226492416,
        reader=reader,
        writer=writer,
        tokens={k: m["cost"] + writer for k, m in reader.items()},
        totals={k: v.sum() for k, v in totals.items()},
        percent={k: v.mean() * 100 / 36864 for k, v in totals.items()},
        tests=effects,
        crossed=changes,
    )


def audit(replication, policy):
    need(rep.sha(replication) == PARENT, "frozen decisions")
    with ZipFile(policy) as z, ZipFile(replication) as r:
        checks = integrity(z)
        meta = json.loads(z.read("manifest.json"))
        cfg = meta["settings"]
        need(
            checks["manifest.json"] == PANEL
            and checks["questions.json"] == meta["questions"]
            and cfg["tests"] == TESTS
            and cfg["source"] == PARENT
            and cfg["stats"] == [163, 10000, 159162],
            "version",
        )
        cs = json.loads(z.read("questions.json"))
        table = validate_bank(cs, cfg)
        links, data = tokens(z, meta, cs, table)
        answers = judgments(z, cs, table, links, data)
        bits, obs = assembly(z, cs, table, answers)
        calculated = verify_counts(bits, obs, r)
        check_equal(calculated, json.loads(z.read("summary.json")), "policy")
        print(
            "VERIFIED", 12288, 6144, 12800 * 4, 3 * 1536 * 6 * 4, 226492416, len(TESTS)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("replication", type=Path)
    p.add_argument("policy", type=Path)
    a = p.parse_args()
    audit(a.replication, a.policy)
