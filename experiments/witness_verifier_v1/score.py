"""Score once per distinct endpoint and compare all selectors on the same cases."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import os

from experiments.dcp_external_v2.reference import check_vector
from experiments.feedback_active_v3.runtime import seed_for
from experiments.pbit_dual_v1.report import paired, summarize
from experiments.pbit_joint_v1.search import episode
from experiments.pbit_stack_v1 import common as stack
from experiments.pbit_stack_v1.cpu import evaluate, native
from qihc.experiment_runtime.storage import load, save, worker_lock, value_digest
from qihc.generic.bounded import violations, objective
from .common import ARCHIVE, JUDGES, RUN, SOURCES, path, state
from . import tempering

SELECTORS = [
    "incumbent",
    "candidate",
    "valid_fallback",
    *(j + "_" + s for j in JUDGES for s in SOURCES),
]


def score_case(c):
    target = path("scored", c)
    if target.exists():
        return
    left = load(path("incumbent", c))
    right = load(path("candidate", c))
    new = right["model"]
    hist = load(path("history", c))
    matched = load(path("fingerprints", c)).get(value_digest(new))
    reference = load(path("reference", c))
    dcp = c["dataset"] == "dcp"
    selected = dict(
        incumbent=0, candidate=1, valid_fallback=int(left is None and new is not None)
    )
    telemetry = {}
    probes = load(path("probes", c))
    cache = {}

    def original(x):
        key = tuple(x)
        if key not in cache:
            if dcp:
                try:
                    r = check_vector(reference["ref"], x)
                except RuntimeError as exc:
                    if "Reference check inconclusive:" not in str(exc):
                        raise
                    cache[key] = (None, None)
                    return cache[key]
                cache[key] = (
                    r["feasible"],
                    r["gap"],
                )  # smaller proven-reference gap is better
            else:
                gold = reference["gold"]
                cache[key] = (
                    violations(gold, x).sum() == 0,
                    float(objective(gold, x))
                    * (1 if gold["objective"]["sense"] == "min" else -1),
                )
        return cache[key]

    for judge in JUDGES:
        verdicts = load(path(judge, c))
        for src in SOURCES:
            verdict, probe = verdicts[src], probes[src]
            name = judge + "_" + src
            selected[name] = verdict["choice"]
            stats = Counter(
                calls=verdict["calls"],
                tokens=verdict["tokens"],
                judge_seconds=verdict["seconds"],
                probe_seconds=probe["seconds"],
                attempts=probe["attempts"],
                questions=len(probe["queries"]),
                has_disagreement=int(bool(probe["queries"])),
            )
            for q, p in zip(probe["queries"], verdict["probabilities"]):
                feasible, value = original(q["x"])
                if feasible is None:
                    stats["reference_unknown"] += 1
                    continue
                if q["y"] is None:
                    label = feasible
                else:
                    other, value2 = original(q["y"])
                    if other is None:
                        stats["reference_unknown"] += 1
                        continue
                    if not (feasible and other):
                        stats["invalid_order_premise"] += 1
                        continue
                    label = value < value2
                if p is not None:
                    stats["judged"] += 1
                    stats["correct"] += int((p >= 0.5) == label)
                    stats["brier_sum"] += (p - int(label)) ** 2
            telemetry[name] = stats

    rows = {}
    for t in ("schedule", "scip"):
        for s in stack.seed_list(c, t):
            a = hist[f"champion__{t}__{s}"]
            fp = path(f"candidate_scores/{t}/{s}", c)
            if new == left:
                b = a
            elif matched is not None:
                b = hist[f"{matched}__{t}__{s}"]
            elif fp.exists():
                b = load(fp)
            else:
                if new is None:
                    ep = dict(x=None, status="input_invalid")
                elif t == "schedule":
                    ep = episode(
                        new, c["id"], dict(stack.SEARCH, seed=s), lambda *_: "cool"
                    )
                else:
                    ep = native(
                        path("candidate", c),
                        path("episodes/scip", c),
                        "scip",
                        s if dcp else seed_for(c["id"], "terminal"),
                        traced=not dcp,
                    )
                b = evaluate(dcp, reference, reference["ref"], ep)
                b["valid"] = new is not None
                save(fp, b)
            rows[f"{t}_{s}"] = [a, b]
    for t in ("ladder", "exchange"):
        for s in stack.seed_list(c, t):
            ends = []
            for name, model in (("incumbent", left), ("candidate", new)):
                dest = path(f"terminal_scores/{name}/{t}/{s}", c)
                if ends and left == new:
                    row = ends[0]
                elif dest.exists():
                    row = load(dest)
                else:
                    ep = (
                        dict(x=None, status="input_invalid")
                        if model is None
                        else tempering.solve(model, c["id"], s, t == "exchange")
                    )
                    row = evaluate(dcp, reference, reference["ref"], ep)
                    row.update(
                        valid=model is not None,
                        swap_attempts=ep.get("swap_attempts", 0),
                        accepted_swaps=ep.get("accepted_swaps", 0),
                    )
                    save(dest, row)
                ends.append(row)
            rows[f"{t}_{s}"] = ends
    save(
        target,
        dict(
            selected=selected,
            metrics=rows,
            telemetry=telemetry,
            draft_calls=right["calls"],
        ),
    )


def group(items, terminal):
    subset = []
    both, unique_right = 0, 0
    stats = defaultdict(Counter)
    costs = Counter()
    changed_cases = defaultdict(list)
    for c, record in items:
        rs = {a: {} for a in SELECTORS}
        for s in stack.seed_list(c, terminal):
            endpoints = record["metrics"][f"{terminal}_{s}"]
            for name, choice in record["selected"].items():
                rs[name][s] = endpoints[choice]
        first, second = [bool(rs[a][17]["hit"]) for a in ("incumbent", "candidate")]
        both += int(first or second)
        unique_right += int(second and not first)
        for name in SELECTORS:
            if rs[name][17]["hit"] != first:
                changed_cases[name].append(
                    dict(id=c["id"], gain=bool(rs[name][17]["hit"]))
                )
        for name, telemetry in record["telemetry"].items():
            stats[name].update(telemetry)
            stats[name]["selected_candidate"] += record["selected"][name]
        for call in record["draft_calls"]:
            costs.update(
                draft_calls=1,
                draft_seconds=call["seconds"],
                draft_prompt_tokens=call["usage"].get("prompt_tokens", 0),
                draft_output_tokens=call["usage"].get("completion_tokens", 0),
            )
        subset.append((c, rs))
    n = len(items)
    count = len(stack.seed_list(items[0][0], terminal))
    metrics = {}
    for name in SELECTORS:
        s = summarize([r[name] for _, r in subset], n, count)
        metrics[name] = {
            k: s[k]
            for k in (
                "hits",
                "valid",
                "feasible",
                "mean_gap",
                "gap_cases",
                "mean_hit",
                "repeats_expected",
                "repeats_completed",
            )
        }
        primary = [r[name][17] for _, r in subset]
        for metric in ("attempts", "seconds", "swap_attempts", "accepted_swaps"):
            metrics[name][metric] = sum(r.get(metric) or 0 for r in primary)
    comparisons = [(a, "incumbent") for a in SELECTORS[1:]] + [
        ("trained_pbit", "frozen_pbit"),
        ("trained_pbit", "trained_uniform"),
        ("trained_pbit", "valid_fallback"),
        ("frozen_pbit", "frozen_uniform"),
        ("trained_pbit_clamp", "trained_pbit"),
        ("trained_pbit_clamp", "trained_uniform"),
        ("trained_pbit_clamp", "frozen_pbit_clamp"),
        ("trained_pbit_clamp", "valid_fallback"),
    ]
    return dict(
        cases=n,
        arms=metrics,
        oracle_union_hits=both,
        new_only_hits=unique_right,
        paired={a + " - " + b: paired(subset, a, b) for a, b in comparisons},
        changed_cases=dict(changed_cases),
        additional_draft_cost=costs,
        verifier_stats=dict(stats),
    )


def finish():
    m = state(True)
    if not all((RUN / "done" / f"judge_{i}.json").exists() for i in range(4)):
        raise ValueError("Four scoring-independent judge shards must finish first")
    cohort = load(RUN / "cases.json")
    with worker_lock(RUN / "finish.lock"):
        with ProcessPoolExecutor(
            max_workers=int(os.getenv("QIHC_CPU_WORKERS", "6"))
        ) as pool:
            for i, _ in enumerate(pool.map(score_case, cohort), 1):
                if i % 50 == 0:
                    print("scored", i, flush=True)
        items = [(c, load(path("scored", c))) for c in cohort]
        nlco = [r for r in items if r[0]["dataset"] == "nlco"]
        dcp = [r for r in items if r[0]["dataset"] == "dcp"]
        groups = dict(
            nlco780=nlco,
            dcp210=dcp,
            dcp159=[r for r in dcp if r[0]["main"]],
            nlco_main=[r for r in nlco if r[0]["stage"] == "main"],
            nlco_scale=[r for r in nlco if r[0]["stage"] == "scale"],
        )
        old = load(ARCHIVE)
        result = {}
        for name, members in groups.items():
            result[name] = {
                t: group(members, t) for t in ("schedule", "scip", "ladder", "exchange")
            }
            cross = []
            for c, r in members:
                arms = {}
                for arm in ("incumbent", "trained_pbit_clamp"):
                    for t in ("schedule", "ladder", "exchange"):
                        arms[arm + "_" + t] = {
                            17: r["metrics"][t + "_17"][r["selected"][arm]]
                        }
                cross.append((c, arms))
            result[name]["search_pairs"] = {
                a + " - " + b: paired(cross, a, b)
                for a, b in (
                    ("incumbent_ladder", "incumbent_schedule"),
                    ("incumbent_exchange", "incumbent_ladder"),
                    ("incumbent_exchange", "incumbent_schedule"),
                    ("trained_pbit_clamp_exchange", "trained_pbit_clamp_ladder"),
                    ("trained_pbit_clamp_exchange", "incumbent_schedule"),
                )
            }
            for t in ("schedule", "scip"):
                past = old["groups"][name]["arms"]["champion__" + t]
                if result[name][t]["arms"]["incumbent"]["hits"] != past["hits"]:
                    raise ValueError("Frozen champion score mismatch")
            result[name]["published_comparators"] = {
                k: {metric: r[metric] for metric in ("hits", "feasible", "mean_hit")}
                for k, r in {
                    **old["groups"][name]["arms"],
                    **old["groups"][name]["traditional"],
                }.items()
            }
        validation = {}
        for j in JUDGES:
            rows = load(RUN / f"validation_{j}.json")
            strata = defaultdict(Counter)
            for r in rows:
                p = r["probability"]
                v = strata[r["dataset"] + "_" + r["task"]]
                v["examples"] += 1
                if p is not None:
                    v["answered"] += 1
                    v["correct"] += int((p >= 0.5) == r["label"])
                    v["brier_sum"] += (p - r["label"]) ** 2
            validation[j] = strata
        save(
            RUN / "report.json",
            dict(
                experiment="E005-1.21",
                complete=True,
                code=m["code"],
                cases=len(items),
                groups=result,
                training=m["counts"],
                validation=validation,
            ),
        )
        for k in ("nlco780", "dcp210", "dcp159"):
            print(k, {a: r["hits"] for a, r in result[k]["schedule"]["arms"].items()})
