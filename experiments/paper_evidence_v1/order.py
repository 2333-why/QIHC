"""Recover order choices, tokens, outcomes and comparisons from the two logits."""

import math
from collections import Counter, defaultdict
from itertools import product

from .verify import audit_decision, check, index, total


ARMS = ("structural", "direct", "incumbent", "exchange", "late")
TESTS = {
    "gain": ("exchange", "structural", "hits"),
    "order": ("exchange", "direct", "hits"),
    "timing": ("exchange", "late", "hits"),
    "model": ("exchange", "structural", "match"),
    "anchor": ("incumbent", "structural", "hits"),
    "placement": ("incumbent", "direct", "hits"),
}
NAMES = ("edge_first", "neighborhood_first")
RULES = ("pair", "star")


def recover(margins, original, reversed_order):
    """Decode each order separately and then compare aligned margins."""
    check(len(margins) == 2 and all(map(math.isfinite, margins)), "finite order scores")
    check(original in RULES and reversed_order in (0, 1), "input orientation")
    choices = (RULES[int(margins[0] < 0)], RULES[int(margins[1] >= 0)])
    contrast = (margins[0] - margins[1]) / 2
    aligned = original if contrast == 0 else RULES[int(contrast < 0)]
    return (
        choices,
        contrast,
        dict(
            structural=original,
            direct=choices[reversed_order],
            incumbent=choices[RULES.index(original)],
            exchange=aligned,
            late=aligned,
        ),
    )


def check_call(r, prompts):
    eligible = int(r["eligible"])
    check(0 <= eligible <= int(r["parsed"]) <= 1, "query eligibility")
    check(int(r["input"]) > 0 and int(r["output"]) > 0, "generation costs")
    for key in ("template", "family", "style", "graph"):
        check(r[key] == prompts[key], "prompt metadata")
    base = r["structural_choice"]
    order = int(r["reversed"])
    check(order in (0, 1), "label order")
    costs = [int(r[n + "_input"]) for n in NAMES]
    if eligible:
        check(all(n > 0 for n in costs), "prompt length")
        margins = []
        for tag in NAMES:
            a, b = [float(r[tag + "_logit_" + k]) for k in "AB"]
            check(r[tag + "_answer"] == "AB"[int(a < b)], "greedy label")
            margins.append(a - b)
        choices, contrast, expected = recover(margins, base, order)
        check(contrast == float(r["contrast"]), "aligned logit difference")
        check(
            tuple(r[k + "_choice"] for k in NAMES) == choices, "order-specific choice"
        )
        which = RULES.index(base)
        tokens = dict(
            structural=(0, 0),
            direct=(costs[order], 1),
            incumbent=(costs[which], 1),
            exchange=(sum(costs), 2),
            late=(sum(costs), 2),
        )
        rules = (
            "At least one endpoint of every link must be selected.",
            "Every vertex must be selected or have a selected neighbor.",
        )
        for i, tag in enumerate(NAMES):
            expected_prompt = [
                "Request",
                prompts["request"],
                "",
                "A. " + rules[i],
                "B. " + rules[1 - i],
                "",
                "Which constraint expresses the request? Answer A or B.",
            ]
            check(prompts[tag].splitlines() == expected_prompt, "option exchange")
    else:
        check(not base and not r["contrast"] and costs == [0, 0], "no-choice rows")
        for n in NAMES:
            check(
                not prompts[n]
                and not any(
                    r[n + "_" + k] for k in ("answer", "logit_A", "logit_B", "choice")
                ),
                "skipped judgments",
            )
        expected = dict.fromkeys(ARMS, "")
        tokens = dict.fromkeys(ARMS, (0, 0))
    seen = {}
    for k in ARMS:
        rule = r[k + "_choice"]
        check(rule == expected[k], "decision rule")
        check(
            (int(r[k + "_extra_input"]), int(r[k + "_extra_output"])) == tokens[k],
            "query costs",
        )
        flag = int(r[k + "_match"])
        check(flag in (0, 1) and seen.setdefault(rule, flag) == flag, "program match")
        if flag and eligible:
            check(rule == ("pair" if r["family"] == "MVC" else "star"), "matched rule")


def check_totals(calls, paths, t):
    sums = index(t("order_totals"), "task", "arm")
    check(len(sums) == 25, "five arms and five scopes")
    for task in ("all", "MVC", "MDS", "open", "select"):
        sub = [v for v in calls.values() if task in ("all", v["family"], v["style"])]
        base = total(sub, "input") + total(sub, "output")
        block_hits = {}
        for arm in ARMS:
            q = sums[task, arm]
            rows = [
                r
                for r in paths[arm].values()
                if task in ("all", r["family"], r["style"])
            ]
            check(len(rows) == 3 * len(sub), "three searches")
            extra = total(sub, arm + "_extra_input")
            emitted = total(sub, arm + "_extra_output")
            cost = base + extra + emitted
            hits = total(rows, "hit")
            block_hits[arm] = hits
            measured = dict(
                n=len(sub),
                valid=total(sub, "parsed"),
                eligible=total(sub, "eligible"),
                correct_choice=sum(
                    r[arm + "_choice"] == ("pair" if r["family"] == "MVC" else "star")
                    for r in sub
                ),
                changes=sum(r[arm + "_choice"] != r["structural_choice"] for r in sub),
                hits=hits,
                covered=total(rows, "seen"),
                feasible=total(rows, "feasible"),
                match=total(sub, arm + "_match"),
                extras=extra,
                generated=emitted,
                base_tokens=base,
                total_tokens=cost,
            )
            for key, val in measured.items():
                check(int(q[key]) == val, "order " + key)
            if hits:
                check(
                    math.isclose(float(q["cost_per_hit"]), cost * 3 / hits),
                    "per-hit tokens",
                )
                check(
                    math.isclose(
                        float(q["savings_per_hit"]),
                        1 - cost * block_hits["structural"] / (base * hits),
                        abs_tol=1e-12,
                    ),
                    "per-hit savings",
                )
            else:
                check(
                    not q["cost_per_hit"] and not q["savings_per_hit"],
                    "undefined unit cost",
                )
            if task == "all":
                print("Order", arm, "hits / extra tokens", hits, extra + emitted)


def audit(t):
    calls = index(t("order_judgments"), "id")
    refs = index(t("order_reference_checks", study="130"), "id")
    prompts = index(t("order_prompts"), "id")
    check(
        len(calls) == 288 and calls.keys() == refs.keys() == prompts.keys(),
        "order sample",
    )
    check(len({r["request"] for r in prompts.values()}) == 48, "48 instructions")
    balance = Counter()
    blocks = Counter()
    graphs = {}
    templates = defaultdict(list)
    for key, r in calls.items():
        g, a, b = r["graph"], r["family"], r["style"]
        balance[r["lane"], a, b, r["reversed"]] += 1
        blocks[g, a, b] += 1
        templates[r["template"]].append(r)
        plan = (r["lane"], r["reversed"], r["template"], r["n"])
        check(graphs.setdefault(g, plan) == plan, "graph-level plan")
        check_call(r, prompts[key])
    check(
        len(graphs) == 72 and len(blocks) == 288 and max(blocks.values()) == 1,
        "graph crossing",
    )
    expected = product("01", ("MVC", "MDS"), ("select", "open"), "01")
    check(balance == Counter(dict.fromkeys(expected, 18)), "crossed design")
    check(len(templates) == 12, "template count")
    for g in templates.values():
        check(
            len(g) == 24 and total(g, "lane") == total(g, "reversed") == 12,
            "template balance",
        )
    paths = {arm: index(t("order_decisions", arm=arm), "id", "seed") for arm in ARMS}
    check(sum(1 for _ in t("order_decisions")) == 4320, "five paired arms")
    mask = {}
    for arm, group in paths.items():
        check(len(group) == 864, "order sample size")
        for key, r in group.items():
            cid = (key[0],)
            call = calls[cid]
            audit_decision(call, refs[cid], r)
            check(r["style"] == call["style"], "wording")
            if arm == "late":
                check(
                    r["seen"] == paths["structural"][key]["seen"],
                    "late uses original pool",
                )
            else:
                # Same graph, request, rule and search seed reuse the same replay.
                ix = key + (call[arm + "_choice"],)
                value = tuple(r[f] for f in ("solution_int", "feasible", "seen", "hit"))
                check(mask.setdefault(ix, value) == value, "same program and seed")
    check_totals(calls, paths, t)
    check_revisions(calls, paths, prompts)
    recorded = index(t("order_contrasts"), "cluster", "test")
    check(len(recorded) == 12, "two fixed families")
    for (level, label), r in recorded.items():
        a, b, metric = TESTS[label]
        check(
            (a, b, metric) == (r["arm"], r["comparator"], r["metric"]),
            "paired definition",
        )
        source = calls if metric == "match" else paths[a]
        effects = []
        grouped = Counter()
        for key, item in source.items():
            if metric == "match":
                d = int(item[a + "_match"]) - int(item[b + "_match"])
            else:
                d = int(item["hit"]) - int(paths[b][key]["hit"])
            effects.append(d)
            grouped[item[level]] += d
        check(
            len(grouped) == int(r["n"]) == {"graph": 72, "template": 12}[level],
            "cluster count",
        )
        check(
            effects.count(1) == int(r["wins"])
            and effects.count(-1) == int(r["losses"]),
            "wins and losses",
        )
        check(
            sum(v > 0 for v in grouped.values()) == int(r["pos"])
            and sum(v < 0 for v in grouped.values()) == int(r["neg"]),
            "positive and negative clusters",
        )
        check(
            abs(sum(effects) / len(effects) * 100 - float(r["delta_pp"])) < 1e-7,
            "paired estimate",
        )


def revision_counts(calls, paths, prompts):
    """Descriptive decomposition, with repeated *texts* counted separately."""
    labels = defaultdict(set)
    seen_keys = {}
    counts = Counter()
    for ix, r in calls.items():
        if int(r["eligible"]):
            for tag in NAMES:
                labels[prompts[ix][tag]].add(r[tag + "_answer"])
            tag = NAMES[RULES.index(r["structural_choice"])]
            seen_keys[ix] = prompts[ix][tag]
        if r["incumbent_choice"] != r["structural_choice"]:
            diff = int(r["incumbent_match"]) - int(r["structural_match"])
            counts[{1: "fixed", 0: "unchanged", -1: "spoiled"}[diff]] += 1
    counts["texts"] = len(labels)
    counts["conflicting"] = sum(len(a) > 1 for a in labels.values())
    unstable = {k for k, msg in seen_keys.items() if len(labels[msg]) > 1}
    counts["dependent"] = len(unstable)
    for key, r in paths["incumbent"].items():
        p = paths["structural"][key]
        win = int(r["hit"]) - int(p["hit"])
        if win > 0:
            counts["present" if int(p["seen"]) else "absent"] += 1
        if win < 0:
            counts["lost"] += 1
        counts[r["style"]] += win
        if (key[0],) in unstable:
            counts["dependent_before"] += int(p["hit"])
            counts["dependent_after"] += int(r["hit"])
    return counts


def check_revisions(calls, paths, prompts):
    expected = Counter(
        fixed=22,
        spoiled=3,
        texts=94,
        conflicting=4,
        dependent=12,
        dependent_before=3,
        dependent_after=14,
        present=26,
        absent=34,
        lost=9,
        open=51,
    )
    got = revision_counts(calls, paths, prompts)
    check(got == expected, "incumbent revision analysis")
    print(
        "Incumbent gains absent / present / losses",
        got["absent"],
        got["present"],
        got["lost"],
    )
