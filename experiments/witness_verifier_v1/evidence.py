"""Source-only binary questions on concrete assignments; candidates never enter the judge prompt."""

import json
import re
from itertools import combinations

import numpy as np

from experiments.boundary_feedback_v1.policy import signatures
from experiments.pbit_dual_v1.methods import bit_responses
from qihc.generic.factor_search import encoding
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.feedback.search import sample


def prompt(case, x, y=None):
    def compact(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    question = "Does X satisfy every original requirement?"
    if y is not None:
        question = (
            "Assuming X and Y are feasible, is X strictly better than Y under "
            "the original objective? A tie counts as no."
        )
    body = (
        "Read ORIGINAL and its variable convention. Answer 1 for yes, 0 for no.\n"
        + case["question"]
        + "\nVariable order: "
        + compact(case["variable_names"])
        + "\nX="
        + compact(x)
    )
    if y is not None:
        body += "\nY=" + compact(y)
    return body + "\n" + question


def uniform(model, rng, count):
    return rng.integers(
        [v["lower"] for v in model["variables"]],
        [v["upper"] + 1 for v in model["variables"]],
        size=(count, len(model["variables"])),
    ).tolist()


def states(models, cid, kind):
    """Compare uniform, free heat bath and conditional-disagreement clamping at 96 endpoints."""
    pool = []
    attempts = 0
    target = None
    initial = [None, None]
    for j, temperature in enumerate((0.5, 0.25, 1.0)):
        if (
            j == 1
            and kind == "pbit_clamp"
            and models[0]["variables"] == models[1]["variables"]
        ):
            sites = list(enumerate(encoding(models[0])[0]))
            # Cap diagnostic work; deterministic coverage of the bit index range.
            sites = [
                sites[k]
                for k in np.linspace(0, len(sites) - 1, min(12, len(sites)), dtype=int)
            ]
            if sites:
                points = np.asarray(pool)
                a, b = [bit_responses(m, points, 0.5, sites) for m in models]
                best, (variable, _) = max(
                    sites, key=lambda s: abs(a[s[0]] - b[s[0]]).mean()
                )
                if abs(a[best] - b[best]).mean() > 0:
                    target = variable
        for i, model in enumerate(models):
            rng_seed = seed(cid, "probe", i, j)
            if kind == "uniform":
                pool.extend(uniform(model, np.random.default_rng(rng_seed), 16))
            else:
                clamps = {}
                if j and target is not None:
                    clamps[target] = model["variables"][target][
                        "lower" if j == 1 else "upper"
                    ]
                result = sample(
                    model,
                    3600,
                    rng_seed,
                    chains=16,
                    temperature=temperature,
                    initial=initial[i],
                    clamps=clamps,
                    read_q=False,
                    max_steps=64,
                )
                pool.extend(result["final"])
                attempts += result["transition_attempts"]
                if j == 0:
                    initial[i] = result["final"]
    return sorted(set(tuple(x) for x in pool)), attempts, target


def parent_id(cid):
    return re.split(r"__(?:variant\d+|clamp_|cost_)", cid, maxsplit=1)[0]


def questions(models, pool, cid, limit=6):
    """Pick distinct disagreements. A reversed comparison cannot vote a second time."""
    if not pool:
        return []
    xs = [list(x) for x in pool]
    (f, v), (g, w) = [signatures(m, xs) for m in models]
    buckets = [[], []]
    for i in np.flatnonzero(f != g):
        buckets[0].append(dict(x=xs[i], y=None, left=int(f[i]), right=int(g[i])))
    for i, j in combinations(np.flatnonzero(f & g), 2):
        if (v[i] < v[j]) == (w[i] < w[j]):
            i, j = j, i
        if (v[i] < v[j]) != (w[i] < w[j]):
            buckets[1].append(
                dict(x=xs[i], y=xs[j], left=int(v[i] < v[j]), right=int(w[i] < w[j]))
            )
    rng = np.random.default_rng(seed(cid, "questions"))
    for bucket in buckets:
        rng.shuffle(bucket)
    selected = []
    used = set()
    while any(buckets) and len(selected) < limit:
        for bucket in buckets:
            if bucket and len(selected) < limit:
                q = bucket.pop()
                assignments = {tuple(x) for x in (q["x"], q["y"]) if x is not None}
                if assignments.isdisjoint(used):
                    selected.append(q)
                    used.update(assignments)
    return selected


def decision(probabilities, queries):
    if len(probabilities) != len(queries):
        raise ValueError("Missing verifier probabilities")
    votes = [0, 0]
    for p, q in zip(probabilities, queries):
        if p is None or 0.25 < p < 0.75:
            continue
        votes[int(int(p >= 0.75) == q["right"])] += 1
    return int(votes[1] >= 2 and votes[0] == 0), votes


def train_rows(corpus, test):
    """Re-label training assignments, balancing truth values within task and source."""
    rows, seen = [], set()
    test_questions = {c["question"] for c in test}
    test_ids = {c["id"] for c in test}
    test_templates = {c["template"] for c in test if c["dataset"] == "dcp"}
    for dataset in ("nlco", "dcp"):
        for r in corpus[dataset]:
            c, gold = r["case"], r["gold"]
            if (
                c["question"] in test_questions
                or parent_id(c["id"]) in test_ids
                or (dataset == "dcp" and c["template"] in test_templates)
            ):
                raise ValueError("Train/test overlap")
            starts = []
            for card in r["cards"]:
                starts.append(card["x"])
                if "y" in card:
                    starts.append(card["y"])
            # Include a low-energy assignment, even on gold rows with no previous error cards.
            sampled = sample(
                gold,
                3600,
                seed(c["id"], "gold"),
                chains=16,
                temperature=0.25,
                read_q=False,
                max_steps=64,
            )
            starts += [sampled["x"], *sampled["final"]]
            starts += uniform(gold, np.random.default_rng(seed(c["id"], "train")), 24)
            xs = [list(x) for x in dict.fromkeys(map(tuple, starts))]
            f, cost = signatures(gold, xs)
            examples = {}
            for x, feasible in zip(xs, f):
                examples.setdefault(("feasible", int(feasible)), (x, None))
            valid = np.flatnonzero(f)
            if len(valid) > 1:
                i, j = valid[np.argmin(cost[valid])], valid[np.argmax(cost[valid])]
                if cost[i] < cost[j]:
                    examples["order", 1] = xs[i], xs[j]
                    examples["order", 0] = xs[j], xs[i]
            for (task, label), (x, y) in examples.items():
                request = prompt(c, x, y)
                if request not in seen:
                    seen.add(request)
                    rows.append(
                        dict(
                            prompt=request,
                            label=label,
                            id=c["id"],
                            dataset=dataset,
                            task=task,
                        )
                    )
    return rows
