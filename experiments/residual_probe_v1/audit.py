"""Check archived answers and independently reconstruct every probe budget."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from experiments.anonymous_program_v1.audit import permute, hashed, need, integrity
from experiments.paper_evidence_v1.questions import solve
from qihc.experiment_runtime.paired_audit import check_equal, recalculate
from qihc.experiment_runtime.pbit_control import seed
from .kernel import search

SOURCE = "da17fe0fbc226a32b1be1c31f399a126d612fe5f9bedabd82773019486644f13"
LABELS = ("rows", "unit", "random")


def effort(p, s, dense):
    if dense:
        return "dense", [0, 0, 112, 0]
    if not p.rows:
        return "free", [37, 0, 112, 0]
    connected = defaultdict(set)
    touched = set()
    for a, _, _ in p.rows:
        ids = {i for i, v in enumerate(a) if v}
        for i in ids:
            connected[i].update(ids)
        touched.update(ids)
    for a, b, v in p.quadratic:
        if v and a != b:
            connected[a].add(b)
            connected[b].add(a)
    rng = np.random.default_rng(seed("anonymous", s, "free162"))
    room = 111
    full = 1
    done = multi = 0
    for _ in range(37):
        selected = set()
        for v in rng.permutation(len(p.linear)):
            if selected.isdisjoint(connected[v]):
                selected.add(v)
        d = len(selected.intersection(touched))
        cost = 2 + max(1, d)
        full += cost
        multi += d > 1
        if room >= 3:
            done += 1
            room = max(0, room - cost)
    return "coupled" if multi else "single", [done, room, full, multi]


def verify(t):
    head, c, old, rr, h, replay = t
    i = c["index"]
    m = c["programs"][0]
    n = c["n"]
    need(sorted(solve(c["family"], n, c["original"])) == c["goals"], "reference")
    entry = dict(key=hashed([head, i, m]), check=hashed(rr), data=rr)
    need(hashed(entry) == h, "frozen results")
    correct = []
    for s, prior, r in zip(range(4101, 4117), old, rr, strict=True):
        need(prior["seed"] == r["seed"] == s, "seed")
        answers = r["choices"]
        need(
            len(answers) == 3 and answers[0] == prior["choices"][0],
            "published solution",
        )
        if m is None:
            need(
                answers == [None] * 3
                and r["signature"] is None
                and r["cost"] is None
                and r["status"] == "missing",
                "invalid",
            )
        else:
            generator = np.random.default_rng([165, i, s])
            order = generator.permutation(n).tolist()
            p, dense = permute(m, order, generator)
            need(
                hashed(p) == prior["code"][0] == r["signature"], "matching permutation"
            )
            tag, cost = effort(p, s, dense)
            need((tag, cost) == (r["status"], r["cost"]), "cost")
            need(all(type(a) == int and 0 <= a < 2**n for a in answers), "answers")
            if tag != "coupled":
                need(len(set(answers)) == 1, "inert")
            if replay:
                outs, billing, label = search(p, s)
                masks = [
                    sum((int(x) << k) for x, k in zip(bits, order, strict=True))
                    for bits in outs
                ]
                need((masks, billing, label) == (answers, cost, tag), "full replay")
        correct.append([int(a in c["goals"]) for a in answers])
    return correct


def audit(base, archive, workers, replay):
    need(hashlib.sha256(base.read_bytes()).hexdigest() == SOURCE, "source")
    with ZipFile(base) as z:
        integrity(z)
        original, ref, prior = [
            json.loads(z.read(n + ".json")) for n in ("cases", "returns", "plan")
        ]
    with ZipFile(archive) as z:
        checks = integrity(z)
        plan, frozen, runs, summary = [
            json.loads(z.read(n + ".json"))
            for n in ("plan", "frozen", "returns", "summary")
        ]
    need(
        plan["arms"] == list(LABELS)
        and plan["chains"] == 16
        and plan["budget"] == 1792
        and plan["writer"] == "fresh"
        and frozen["plan"] == checks["plan.json"]
        and plan["source"] == prior,
        "plan",
    )
    need([c["index"] for c in original] == list(range(432)), "cases")
    tasks = [
        (frozen["plan"], c, old, r, h, replay)
        for c, old, r, h in zip(original, ref, runs, frozen["hashes"], strict=True)
    ]
    with ProcessPoolExecutor(workers) as pool:
        valid = np.asarray(list(pool.map(verify, tasks)))
    need(valid.shape == (432, 16, 3), "extent")
    strata = defaultdict(list)
    families = defaultdict(list)
    for i, c in enumerate(original):
        strata[c["family"], c["n"]].append(i)
        families[c["family"]].append(i)
    need(len(strata) == 18 and {len(q) for q in strata.values()} == {24}, "strata")
    changes = {
        k: 100 * (valid[:, :, 0] - valid[:, :, i]) for i, k in enumerate(LABELS) if i
    }
    check_equal(recalculate(changes, strata, 166), summary["tests"], "stats")

    def totals(ids):
        costs = [0] * 4
        cnt = Counter()
        for i in ids:
            for obs in runs[i]:
                cnt[obs["status"]] += 1
                if obs["status"] == "coupled":
                    for j, w in enumerate(obs["cost"]):
                        costs[j] += w
        hit = {k: int(valid[ids, :, i].sum()) for i, k in enumerate(LABELS)}
        return dict(
            questions=len(ids),
            positions=16 * len(ids),
            statuses=dict(cnt),
            hits=hit,
            active_totals=costs,
            percent={k: 100 * v / (16 * len(ids)) for k, v in hit.items()},
        )

    check_equal(totals(list(range(432))), summary["overall"], "all")
    check_equal(
        {k: totals(v) for k, v in families.items()}, summary["family"], "groups"
    )
    print(
        "VERIFIED",
        len(tasks),
        sum(len(c["goals"]) for c in original),
        valid.size,
        len(changes),
        replay,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("base", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    audit(args.base, args.archive, args.workers, args.replay)
