"""Release-only verification of permutations, masks, exact answers and statistics."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from qihc.experiment_runtime.paired_audit import recalculate, check_equal
from experiments.chain_witness_v1.audit import integrity, need
from experiments.paper_evidence_v1.questions import solve
from .kernel import Program, solve as solver

ARMS = ("guided", "local", "samples", "sft")


def hashed(v):
    return sha256(
        json.dumps(v, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def permute(m, order, generator):
    # Build the inverse mapping with list.index, and count conflicting unordered
    # pairs as sets, independently of the solver's matrix representation.
    q = m["objective"]
    edges = []
    support = set()
    for i, j, w in q["quadratic"]:
        a, b = sorted((order.index(i), order.index(j)))
        edges.append((a, b, w))
        if i != j and w:
            support.add((a, b))
    generator.shuffle(edges)
    cons = []
    for r in m["constraints"]:
        vals = tuple(r["a"][j] for j in order)
        cons.append((vals, r["op"], r["rhs"]))
        for a, x in enumerate(vals):
            if x:
                support.update((a, b) for b in range(a + 1, len(order)) if vals[b])
    generator.shuffle(cons)
    z = Program(
        q["sense"], tuple(q["linear"][j] for j in order), tuple(edges), tuple(cons)
    )
    return z, len(support) * 2 == len(order) * (len(order) - 1)


def trial(args):
    panel, case, rows, checksum, replay = args
    i, n = case["index"], case["n"]
    found = solve(case["family"], n, case["original"])
    need(sorted(found) == case["goals"], "optima")
    need(
        len(rows) == 16 and [r["seed"] for r in rows] == list(range(4101, 4117)),
        "seeds",
    )
    header = dict(
        key=hashed([panel, i, case["programs"]]), check=hashed(rows), data=rows
    )
    need(hashed(header) == checksum, "frozen outputs")
    for r in rows:
        gen = np.random.default_rng([165, i, r["seed"]])
        expected = gen.permutation(n if any(case["programs"]) else 0).tolist()
        need(r["order"] == expected, "index order")
        need(len(r["choices"]) == 4, "outputs")
        for j, m in enumerate(case["programs"]):
            out = r["choices"][3:] if j else r["choices"][:3]
            if m is None:
                need(
                    all(u is None for u in out)
                    and r["dense"][j] is None
                    and r["code"][j] is None,
                    "parse failure",
                )
                continue
            p, dense = permute(m, expected, gen)
            need(
                hashed(p) == r["code"][j] and r["dense"][j] == dense,
                "numerical program",
            )
            need(all(isinstance(y, int) and 0 <= y < 1 << n for y in out), "mask")
            if dense:
                need(len(set(out)) == 1, "fully coupled")
            if replay:
                results, branch = solver(p, r["seed"], not j)
                masks = [
                    sum(int(v) << k for k, v in zip(expected, vec, strict=True))
                    for vec in results
                ]
                need(masks == out and branch == dense, "replay")
    return [[int(v in found) for v in r["choices"]] for r in rows]


def audit(filename, workers=1, replay=False):
    with ZipFile(filename) as z:
        checks = integrity(z)
        plan, freeze, original, answers, summary = [
            json.loads(z.read(n + ".json"))
            for n in ("plan", "frozen", "cases", "returns", "summary")
        ]
    need(freeze["plan"] == checks["plan.json"] and len(freeze["hashes"]) == 432, "plan")
    need(
        plan["arms"] == list(ARMS)
        and plan["seeds"] == list(range(4101, 4117))
        and plan["budget"] == 1792
        and plan["stages"] == ["fresh", "sft"],
        "scheme",
    )
    need(
        [c["index"] for c in original] == list(range(432)) and len(answers) == 432,
        "indices",
    )
    need(hashed([r["programs"] for r in original]) == plan["raw"], "programs")
    tasks = [
        (freeze["plan"], c, r, d, replay)
        for c, r, d in zip(original, answers, freeze["hashes"], strict=True)
    ]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            hits = np.array(list(pool.map(trial, tasks)))
    else:
        hits = np.array(list(map(trial, tasks)))
    strata = defaultdict(list)
    for j, c in enumerate(original):
        strata[c["family"], c["n"]].append(j)
    need(len(strata) == 18 and set(map(len, strata.values())) == {24}, "partition")
    changes = {
        name: 100 * (hits[:, :, 0] - hits[:, :, j]) for j, name in enumerate(ARMS) if j
    }
    check_equal(recalculate(changes, strata, 165), summary["tests"], "paired")

    def compare(indices, given):
        present = hits[indices]
        check_equal(
            dict(
                questions=len(indices),
                positions=len(indices) * 16,
                dense=sum(answers[i][0]["dense"][0] is True for i in indices),
                missing=sum(answers[i][0]["choices"][0] is None for i in indices),
                hits={a: present[:, :, j].sum() for j, a in enumerate(ARMS)},
                percent={a: present[:, :, j].mean() * 100 for j, a in enumerate(ARMS)},
            ),
            given,
            "totals",
        )

    compare(list(range(432)), summary["overall"])
    names = {c["family"] for c in original}
    need(
        names == set(summary["family"]) == set(summary["without"]) and len(names) == 6,
        "families",
    )
    for f in names:
        for include, label in ((True, "family"), (False, "without")):
            ids = [i for i, c in enumerate(original) if (c["family"] == f) == include]
            compare(ids, summary[label][f])
    print(
        "VERIFIED",
        len(original),
        sum(len(o["goals"]) for o in original),
        hits.size,
        len(changes),
        replay,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    audit(a.archive, a.workers, a.replay)
