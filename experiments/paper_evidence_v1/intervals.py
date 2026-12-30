"""Recompute paired intervals, sign flips and Holm tests from the paper tables."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .verify import Tables, check, index


def estimates(values):
    """5,000 paired percentile draws, then 5,000 two-sided sign flips."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    check(x.ndim == 1 and n and np.isfinite(x).all(), "nonempty finite effects")
    rng = np.random.default_rng(17)
    sample = rng.integers(0, n, (5000, n))
    lo, hi = np.quantile(x[sample].mean(axis=1), [0.025, 0.975])
    flips = 2 * rng.integers(0, 2, (5000, n)) - 1
    extremes = np.count_nonzero(np.abs(flips @ x) >= abs(x.sum()) - 1e-10)
    return x.mean() * 100, lo * 100, hi * 100, (1 + extremes) / 5001


def holm(ps):
    adjusted = {}
    running = 0
    for j, (name, p) in enumerate(sorted(ps.items(), key=lambda pair: pair[1])):
        running = max(running, min(1.0, p * (len(ps) - j)))
        adjusted[name] = running
    return adjusted


def cluster(rows, field, difference, size, *, sort=False):
    groups = defaultdict(list)
    for r in rows:
        groups[r[field]].append(difference(r))
    check(groups and all(len(v) == size for v in groups.values()), field + " balance")
    keys = list(groups)
    if sort:
        keys.sort(key=int if field == "template" else str)
    return [sum(groups[k]) / size for k in keys]


def compare(label, effects, recorded, fields, *, n_tests=4):
    check(
        len(effects) == n_tests and effects.keys() == recorded.keys(), label + " family"
    )
    measured = {key: estimates(x) for key, x in effects.items()}
    adj = holm({k: v[-1] for k, v in measured.items()})
    for k, v in measured.items():
        got = (*v, adj[k])
        expected = tuple(float(recorded[k][field]) for field in fields)
        if not np.allclose(got, expected, rtol=0, atol=1e-7):
            raise ValueError(f"{label} {k} {got} != {expected}")
    print(label, len(effects), "paired contrasts verified")


def get_effect(r, test):
    a, c = int(r["full"]), int(r["full_seen"])
    if test == "upper":
        return a - int(r["local_seen"])
    if test == "late":
        return a - int(r["late"])
    check(test in ("feedback", "guidance"), "change type")
    ctrl = "raw" if test == "feedback" else "local"
    gain = a - int(r[ctrl])
    encounters = c - int(r[ctrl + "_seen"])
    avoided = gain - encounters
    return avoided - encounters if test == "feedback" else encounters - avoided


def main_tables(t):
    s = list(t("selection_limits_by_run", writer="Qwen3-32B", panel="New"))
    sft = index(
        t("selection_limits_by_run", writer="Qwen3-32B SFT", panel="New"), "id", "seed"
    )
    sample = index(t("readout_runs", panel="novel"), "id", "seed")

    def delta(r, k):
        key = r["id"], r["seed"]
        if k == "SFT":
            ctrl = sft[key]["full"]
        elif k == "sampled":
            ctrl = sample[key]["final_sampled"]
        elif k == "sft_seen":
            ctrl = sft[key]["full_seen"]
        else:
            ctrl = r[k]
        return int(r["full"]) - int(ctrl)

    primary = ("SFT", "raw", "local", "sampled")
    compare(
        "Primary",
        {k: cluster(s, "id", lambda r: delta(r, k), 3) for k in primary},
        {r["check"]: r for r in t("writer_primary_tests")},
        ("gain", "lower", "upper", "p", "holm"),
    )
    controls = {
        "without_feedback": "raw_seen",
        "without_guidance": "local_seen",
        "without_continuation": "sft_seen",
        "late": "late",
    }
    compare(
        "Selection",
        {
            name: cluster(s, "id", lambda r: delta(r, k), 3)
            for name, k in controls.items()
        },
        {r["contrast"]: r for r in t("selection_tests", panel="Qwen3-32B")},
        ("points", "low", "high", "unadjusted", "adjusted"),
    )
    for panel, name, size, limits in (
        ("Paired", "graph_contrasts", 12, ("low", "high")),
        ("Named", "named_tests", 3, ("lo", "hi")),
    ):
        points = list(t("selection_limits_by_run", writer="Qwen3-32B", panel=panel))
        keys = ("feedback", "guidance", "upper", "late")
        compare(
            panel,
            {
                k: cluster(
                    points, "cluster", lambda r: get_effect(r, k), size, sort=True
                )
                for k in keys
            },
            {r["test"]: r for r in t(name)},
            ("points", *limits, "p", "holm"),
        )
    controls = {}
    for panel, size in (("new", 3), ("paired", 12)):
        data = list(t("charged_trajectories", panel=panel))
        for k in ("greedy", "coin"):
            controls[(panel, k)] = cluster(
                data,
                "graph",
                lambda r: int(r["full_online"]) - int(r[k + "_online"]),
                size,
                sort=True,
            )
    compare(
        "Transitions",
        controls,
        index(t("charged_tests"), "panel", "control"),
        ("delta", "low", "high", "p", "holm"),
    )


def semantic_tables(t):
    calls = list(t("semantic_judgments"))
    witness = list(t("semantic_decisions", arm="witness"))
    other = index(t("semantic_decisions"), "arm", "id", "seed")
    for level, n in (("graph", 2), ("template", 12)):
        effects = {
            "match": cluster(
                calls,
                level,
                lambda r: int(r["witness_match"]) - int(r["structural_match"]),
                n,
                sort=True,
            )
        }
        for label, arm in [
            ("hit", "structural"),
            ("late", "late"),
            ("direct", "direct"),
        ]:

            def diff(r):
                return int(r["hit"]) - int(other[arm, r["id"], r["seed"]]["hit"])

            effects[label] = cluster(witness, level, diff, n * 3, sort=True)
        compare(
            "Feasibility by " + level,
            effects,
            {r["test"]: r for r in t("semantic_contrasts", cluster=level)},
            ("delta_pp", "lo_pp", "hi_pp", "p", "holm"),
        )


def cut_tables(t):
    from .faces import contrast, COMPARE

    for kind, arms in COMPARE.items():
        effects = {}
        record = index(t(kind + "_tests"), "panel", "other")
        for panel in ("new", "paired"):
            rows = list(t(kind + "_paths", panel=panel, stream="repeat"))
            for other in arms:
                vec = cluster(
                    rows, "graph", lambda r: contrast(r, kind, other), 16, sort=True
                )
                a = record[panel, other]
                check(
                    (len(vec), sum(x > 0 for x in vec), sum(x < 0 for x in vec))
                    == (72, int(a["pos"]), int(a["neg"])),
                    "cut signs",
                )
                effects[panel, other] = vec
        compare(kind, effects, record, ("delta_pp", "lo_pp", "hi_pp", "p", "holm"))


def order_tables(t):
    from .order import TESTS

    calls = list(t("order_judgments"))
    paths = index(t("order_decisions"), "arm", "id", "seed")
    for level, n in (("graph", 4), ("template", 24)):
        effects = {}
        for label, (arm, other, metric) in TESTS.items():
            if metric == "match":

                def diff(r):
                    return int(r[arm + "_match"]) - int(r[other + "_match"])

                effects[label] = cluster(calls, level, diff, n, sort=True)
            else:

                def diff_hit(r):
                    return int(r["hit"]) - int(paths[other, r["id"], r["seed"]]["hit"])

                selected = (r for r in paths.values() if r["arm"] == arm)
                effects[label] = cluster(selected, level, diff_hit, n * 3, sort=True)
        compare(
            "Order by " + level,
            effects,
            {r["test"]: r for r in t("order_contrasts", cluster=level)},
            ("delta_pp", "lo_pp", "hi_pp", "p", "holm"),
            n_tests=6,
        )


def ratio(rows, numerator, denominator):
    """Bootstrap a ratio of totals, never an average of instance ratios."""
    n = len(rows)
    x, y = (
        np.array([int(row[key]) for row in rows]) for key in (numerator, denominator)
    )
    idx = np.random.default_rng(17).integers(0, n, (5000, n))
    den = y[idx].sum(1)
    check(np.all(den > 0), "positive bootstrap denominators")
    samples = 1 - x[idx].sum(1) / den
    return (
        np.array([1 - x.sum() / y.sum(), *np.quantile(samples, [0.025, 0.975])]) * 100
    )


def charge_sensitivity(t):
    """Use the same question resample for both costs and both hit rates."""
    calls = index(
        t(
            "token_calls",
            checkpoint="Qwen3-32B",
            model_tag="base",
            route="two_turn",
            call="2",
        ),
        "id",
    )
    pairs = list(t("token_pairs", baseline="two_turn"))
    check(
        len(calls) == 432 and calls.keys() == index(pairs, "id").keys(), "second inputs"
    )
    reread = np.array([int(calls[row["id"],]["input_tokens"]) for row in pairs])

    def column(field):
        return np.array([int(row[field]) for row in pairs])

    x = np.stack(
        [
            column("program_total"),
            column("baseline_total") - reread,
            reread,
            column("baseline_hit"),
            column("program_guided_hits_of_3"),
        ],
        axis=1,
    )
    sample = np.random.default_rng(17).integers(0, len(x), (5000, len(x)))
    sums = np.vstack((x.sum(0), x[sample].sum(axis=1)))
    program, waived, second, answers, guided = sums.T
    check((sums > 0).all(), "nonempty resampling totals")

    def interval(v):
        return np.array([v[0], *np.quantile(v[1:], [0.025, 0.975])]) * 100

    expected = [
        ((program - waived) / second, [7.052591, 3.837353, 10.244013]),
        (program / waived - 1, [7.102729, 3.865522, 10.316920]),
        (
            1 - 3 * program * answers / (guided * waived),
            [83.651638, 76.995337, 89.527718],
        ),
        (
            1 - 3 * program * answers / (guided * (waived + second)),
            [91.854772, 88.540031, 94.781866],
        ),
    ]
    for values, reference in expected:
        check(
            np.allclose(interval(values), reference, rtol=0, atol=1e-6),
            "charge sensitivity",
        )
    print("Verified second-input threshold and three paired cost intervals")


def costs(t):
    families = list(t("token_savings", group="all", metric="total"))
    check(len(families) == 4, "four direct-answer routes")
    for res in families:
        a = list(t("token_pairs", baseline=res["baseline"]))
        check(len(index(a, "id")) == len(a) == 432, "paired cost sample")
        q = ratio(a, "program_total", "baseline_total")
        expected = [float(res[k]) for k in ("saved_pct", "ci_low_pct", "ci_high_pct")]
        check(
            np.allclose(q, expected, rtol=0, atol=1e-6),
            res["baseline"] + " cost interval",
        )
    config = dict(stage="continued", model="Qwen3-32B")
    paired = sorted(t("token_ablation_pairs", **config), key=lambda r: r["id"])
    check(len(index(paired, "id")) == len(paired) == 432, "yield sample")
    for tag in ("draft_local", "draft_guided", "feedback_local"):
        (res,) = t("token_ablation", route=tag, **config)
        q = ratio(paired, tag + "_hits", "feedback_guided_hits")
        expected = [
            float(res[k]) for k in ("full_reduction_pct", "low_pct", "high_pct")
        ]
        check(np.allclose(q, expected, rtol=0, atol=1e-6), tag + " yield interval")
    print("Verified four paired budget intervals and three per-optimum intervals")


def joint_tables(t):
    """Compare the advantage of guided search before and after correction."""
    readers = index(t("joint_effects"), "panel", "model", "stage")
    questions = index(t("joint_questions"), "panel", "model", "id")
    panels = defaultdict(list)
    for key, r in questions.items():
        panels[key[:2]].append(r)
    check(len(panels) == 4 and len(questions) == 1596, "interaction panels")
    fields = ("delta_pp", "low_pp", "high_pp", "p", "holm")
    effects = {}
    for (panel, model), rows in panels.items():
        n = 300 if panel == "Named" else 432
        repeats = 9 if model == "Qwen3-4B" else 3
        check(
            len(rows) == n and all(int(r["trials"]) == repeats for r in rows),
            "interaction trials",
        )
        changes = {}
        for stage in ("sft", "continued"):
            values = np.array(
                [
                    [
                        int(r[stage + "_" + a])
                        for a in ("raw_local", "raw", "local", "full")
                    ]
                    for r in rows
                ]
            )
            check(
                np.all((values >= 0) & (values <= repeats)),
                "interaction decision counts",
            )
            changes[stage] = (values @ [1, -1, -1, 1]) / repeats
        changes["change"] = changes["continued"] - changes["sft"]
        for stage, diff in changes.items():
            key = panel, model, stage
            effects[key] = diff
            r = readers[key]
            check(
                int(r["questions"]) == n and int(r["trials"]) == n * repeats,
                "joint denominators",
            )
            check(
                (int(r["improved"]), int(r["worse"])) == (sum(diff > 0), sum(diff < 0)),
                "interaction signs",
            )
    contribution = defaultdict(int)
    for r in t("writer_questions", panel="New", model="Qwen3-32B", stage="continued"):
        row = questions["New", "Qwen3-32B", r["id"]]
        vals = []
        for a in ("raw_local", "raw", "local", "full"):
            check(row["continued_" + a] == r[a + "_hits"], "same guided comparison")
            vals.append(int(r[a + "_hits"]))
        contribution[r["family"]] += vals[0] - vals[1] - vals[2] + vals[3]
    check(
        dict(contribution) == dict(MAXCUT=28, MDS=16, MVC=1, MIS=0, MCP=0, KP=0),
        "interaction by family",
    )
    compare("Feedback by search", effects, readers, fields, n_tests=12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    t = Tables(parser.parse_args().path)
    try:
        main_tables(t)
        costs(t)
        if "token_calls.csv" in t.manifest and "new_requests.csv" in t.manifest:
            charge_sensitivity(t)
        semantic_tables(t)
        if "joint_effects.csv" in t.manifest:
            joint_tables(t)
        if "field_paths.csv" in t.manifest:
            cut_tables(t)
        if "order_decisions.csv" in t.manifest:
            order_tables(t)
        if "prospective_tests.csv" in t.manifest:
            from .cuts import tables, effects

            _, programs, rows, tests = tables(t)
            vectors, _ = effects(rows, programs)
            compare(
                "Prospective cuts",
                vectors,
                tests,
                ("delta_pp", "lo_pp", "hi_pp", "p", "holm"),
                n_tests=3,
            )
    finally:
        t.close()


if __name__ == "__main__":
    main()
