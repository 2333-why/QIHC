"""Post-result audit of what was reused in E005-1.163.

No new inference or searches. Check each distinct note context only once,
then collapse the final policy to graph differences for the same six controls.
The new diagnostics are descriptive. They do not replace the original tests.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .audit import PANEL, PARENT, TAGS, cx, integrity, need, read, rep


def identify(rows, predictions, bank):
    # Compare the actual text. No graph ID, output vocabulary, table orientation
    # or ground-truth label may affect the two scored prompts for a fixed note.
    prompts = {}
    outputs = defaultdict(dict)
    usage = Counter()
    all_text = set()
    local = {}
    for r in rows:
        msg = r["prompt"]
        all_text.add(msg)
        if r["query"] not in ("rule_yes", "rule_no"):
            continue
        c = bank[r["id"]]
        f, w, table, order, answer, role = c["settings"]
        key = c["header"] + " " + c["notice"]
        question = r["query"]
        need((r["left"], r["right"]) == ("A", "B"), "labels")
        need(msg.startswith(key + " Which plan") and c["tables"] not in msg, "text")
        usage[key, question] += 1
        info = (f, order, answer, role)
        need(local.setdefault(key, info) == info, "inconsistent target")
        need(prompts.setdefault(msg, (key, question)) == (key, question), "prompt")
        for tag in TAGS:
            row = (
                msg,
                r[tag + "_input"],
                float(r[tag + "_left"]),
                float(r[tag + "_right"]),
            )
            slot = outputs[tag, key]
            need(slot.setdefault(question, row) == row, "different repeated logits")
    need(len(all_text) == 12800 and len(prompts) == 512, "distinct questions")
    need(len(usage) == 512 and set(usage.values()) == {12}, "per prompt")
    need(len(local) == len(set(local.values())) == 256, "unique contexts")
    need(set(Counter(k[0] for k in local.values()).values()) == {8}, "group")
    checked = set()
    decisions = {}
    for r in predictions:
        arm = r["arm"]
        if arm not in ("short", "rule"):
            continue
        tag = r["tag"]
        c = bank[r["id"]]
        key = c["header"] + " " + c["notice"]
        pos, neg = (outputs[tag, key][q] for q in ("rule_yes", "rule_no"))
        margin = (pos[3] - pos[2]) - (neg[3] - neg[2] if arm == "rule" else 0.0)
        need(np.isfinite(margin), "finite")
        choice = int(margin > 0)
        need(choice == int(r["plan"]), "decoded plan")
        checked.add((tag, arm, r["id"]))
        decisions[tag, arm, key] = choice, margin
    need(len(checked) == 3072 * 2 * 4 and len(decisions) == 256 * 2 * 4, "plans")
    table = {}
    for tag in TAGS:
        for arm in ("rule", "short"):
            counts = Counter()
            for key, (f, order, truth, role) in local.items():
                choice, margin = decisions[tag, arm, key]
                ok = int(choice == truth)
                counts["correct"] += ok
                counts["ties"] += int(margin == 0)
                counts["PQ"[role]] += ok
                counts["AB"[truth]] += ok
                counts["first" if order == truth else "last"] += ok
            for a, b in (("P", "Q"), ("A", "B"), ("first", "last")):
                need(max(counts[a], counts[b]) <= 128, "balanced subset")
                need(counts[a] + counts[b] == counts["correct"], "partition")
            table[arm + "_" + tag] = dict(counts)
    return dict(
        all_prompts=len(all_text),
        unique_queries=len(prompts),
        contexts=len(local),
        per_query=12,
        correct_by_reader=table,
    )


def resample(differences, groups, n=cx.REPS):
    # Draw rows only. Use the graph stream of the published two-way check.
    values = np.asarray(differences, dtype=float)
    ids = np.asarray(groups, dtype=int)
    need(ids.ndim == 2, "strata")
    need(sorted(ids.ravel()) == list(range(len(values))), "graph partition")
    s, k = ids.shape
    rng = np.random.default_rng(np.random.SeedSequence(cx.SEED).spawn(2)[0])
    draws = np.empty((n, values.shape[1]))
    for first in range(0, n, 50):
        batch = min(50, n - first)
        js = rng.integers(k, size=(batch, s, k))
        index = ids[np.arange(s)[:, None], js].reshape(batch, -1)
        draws[first : first + batch] = values[index].mean(1)
    return np.quantile(draws, [0.025, 0.975], axis=0).T


def graphs(z, stats):
    rep.integrity(z)
    g = json.loads(z.read("settings.json"))
    proof = json.loads(z.read("optima.json"))
    strata = rep.certify(g, proof)
    h, _ = rep.records(z, g, proof)
    scores = cx.scores(h)
    need(stats["reader"]["rule_fresh"]["patterns"] == [0, 6144, 0, 0], "all pairs 01")
    # For predictions (0,1) each graph contributes 16 seeds times two true directions.
    controls = ("sft", "raw", "sample", "late", "split", "adaptive")
    x = np.column_stack([scores[k][:, 1] for k in ("early", *controls)]) * 100 / 32
    for j, key in enumerate(("rule_fresh", *controls)):
        need(abs(x[:, j].mean() - stats["percent"][key]) < 1e-10, "match " + key)
    diff = x[:, [0]] - x[:, 1:]
    groups = np.array([strata[k] for k in sorted(strata)])
    need(groups.shape == (24, 48), "strata")
    limits = resample(diff, groups)
    rows = {}
    for key, values, interval in zip(controls, diff.T, limits, strict=True):
        if key in stats["crossed"]:
            other = stats["crossed"][key]
            need(abs(other["variance"]["style"]) < 1e-18, "perfect reader")
            need(
                np.allclose(interval, other["range95"], rtol=0, atol=1e-10),
                "cross-check",
            )
        rows[key] = dict(
            percent=stats["percent"][key],
            delta=float(values.mean()),
            range95=interval.tolist(),
            won=int((values > 0).sum()),
            tied=int((values == 0).sum()),
            lost=int((values < 0).sum()),
        )
    return rows


def main(replication, policy, output):
    need(rep.sha(replication) == PARENT, "replication")
    with ZipFile(policy) as z, ZipFile(replication) as base:
        need(integrity(z)["manifest.json"] == PANEL, "policy")
        bank = {r["id"]: r for r in json.loads(z.read("questions.json"))}
        plans = identify(read(z, "queries"), read(z, "decisions"), bank)
        stats = json.loads(z.read("summary.json"))
        rows = graphs(base, stats)
    data = dict(
        replication=PARENT,
        policy=rep.sha(policy),
        plans=plans,
        graph_units=1152,
        graph_seed=cx.SEED,
        draws=cx.REPS,
        reference=stats["percent"]["rule_fresh"],
        controls=rows,
    )
    payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    if output.exists():
        need(output.read_bytes() == payload, "preserve output")
    else:
        with output.open("xb") as f:
            f.write(payload)
    print(
        "DISTINCT",
        plans["contexts"],
        plans["unique_queries"],
        len(rows),
        hashlib.sha256(payload).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("replication", type=Path)
    p.add_argument("policy", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.replication, a.policy, a.output)
