"""Audit the paper's anonymous CSV tables without API, accelerator or model files.

Pass a directory of tables or the evidence ZIP. The included checksum list
checks accidental corruption. Verify the release digest separately. This program
reconstructs point estimates. The separate experiment modules reproduce
trajectories, intervals and multiple-testing corrections.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import StringIO
from pathlib import Path
from zipfile import ZipFile


def check(ok, condition):
    if not ok:
        raise ValueError(f"Evidence mismatch: {condition}")


class Tables:
    """Only access named data in place. No archive members are extracted."""

    def __init__(self, path):
        self.path = Path(path)
        self.archive = None if self.path.is_dir() else ZipFile(self.path)
        try:
            self._verify_manifest()
        except Exception:
            self.close()
            raise

    def _verify_manifest(self):
        raw = self.read("tables.sha256").decode("ascii").splitlines()
        self.manifest = {}
        for line in raw:
            h, name = line.split("  ", 1)
            check(name not in self.manifest and name.endswith(".csv"), "entry")
            check(
                Path(name).name == name and "\\" not in name and ":" not in name,
                "component",
            )
            self.manifest[name] = h
        if self.archive:
            names = self.archive.namelist()
            check(len(set(names)) == len(names), "unique ZIP entries")
            check(
                {x for x in names if x.endswith(".csv")} == set(self.manifest),
                "CSV inventory",
            )
        for name, h in self.manifest.items():
            check(hashlib.sha256(self.read(name)).hexdigest() == h, name)

    def read(self, name):
        if self.archive:
            return self.archive.read(name)
        return (self.path / name).read_bytes()

    def close(self):
        if self.archive:
            self.archive.close()

    def __call__(self, stem, **conditions):
        name = stem + ".csv"
        check(name in self.manifest, "included " + name)
        data = self.read(name).decode("utf-8-sig")
        for row in csv.DictReader(StringIO(data)):
            if all(row[k] == v for k, v in conditions.items()):
                yield row


def index(rows, *fields):
    d = {}
    for r in rows:
        key = tuple(r[f] for f in fields)
        check(key not in d, "duplicate " + str(key))
        d[key] = r
    return d


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def audit_example(t):
    """Reconstruct the opening figure, including all ties, without a solver."""
    rows = sorted(t("cut_example"), key=lambda r: int(r["vertex"]))
    check(
        len(rows) == 15 and [int(r["vertex"]) for r in rows] == list(range(15)),
        "vertex index",
    )
    ids = {r["id"] for r in rows}
    check(len(ids) == 1, "one opening problem")
    cid = ids.pop()
    graph = []
    for r in rows:
        adj = [int(s) for s in r["neighbors"].split()]
        check(len(adj) == len(set(adj)) == int(r["degree"]), "degree")
        graph.append(set(adj))
    check(
        all(
            i != j and 0 <= j < len(rows) and i in graph[j]
            for i, adj in enumerate(graph)
            for j in adj
        ),
        "undirected simple graph",
    )
    edges = [(i, j) for i, adj in enumerate(graph) for j in adj if i < j]
    check(len(edges) == 24, "number of edges")
    coeffs = [int(r["linear"]) for r in rows]
    diff = [len(adj) - b for adj, b in zip(graph, coeffs)]
    check(
        diff == [int(r["shortfall"]) for r in rows]
        and sorted(diff) == [0] * 10 + [1] * 5,
        "five marked vertices",
    )
    scores = []
    for mask in range(1 << len(rows)):
        x = [(mask >> i) & 1 for i in range(len(rows))]
        cut = sum(x[i] ^ x[j] for i, j in edges)
        draft = sum(x[i] * b for i, b in enumerate(coeffs)) - 2 * sum(
            x[i] * x[j] for i, j in edges
        )
        check(
            cut == draft + sum(x[i] * v for i, v in enumerate(diff)),
            "degree projection",
        )
        scores.append((cut, draft))
    target, written = (max(s[k] for s in scores) for k in (0, 1))
    check((target, written) == (19, 17), "maximum cut and predicted maximum")
    dist = Counter(c for c, d in scores if d == written)
    check(dist == {17: 4, 18: 10, 19: 10}, "distribution at the written optimum")
    original = {i for i, (c, _) in enumerate(scores) if c == target}
    if "rank_optima.csv" in t.manifest:
        check(
            original
            == {int(r["solution"]) for r in t("rank_optima", panel="New", id=cid)},
            "reference masks",
        )
    for stage, program, both in (
        ("before", sum(dist.values()), dist[target]),
        ("after", len(original), len(original)),
    ):
        (line,) = t("exact_sets", id=cid, stage=stage)
        check(
            (
                int(line["optimal_decisions"]),
                int(line["program_optima"]),
                int(line["intersection"]),
            )
            == (len(original), program, both),
            "exact sets in example",
        )
    for k, label in enumerate(("cp_sat", "highs", "scip")):
        check(all(r[label] in ("0", "1") for r in rows), "binary solver vector")
        x = sum(int(r[label]) << i for i, r in enumerate(rows))
        check(scores[x] == (17 + k, written), "solver vector " + label)
    print(
        "Figure 1 32768 assignments, cut sizes at draft optimum",
        dict(sorted(dist.items())),
    )


def audit_primary(t):
    """Recreate the four pre-decoding contrasts, pairing within each seed."""
    key = ("id", "seed")
    stages = {
        label: index(t("selection_limits_by_run", writer=label, panel="New"), *key)
        for label in ("Qwen3-32B", "Qwen3-32B SFT")
    }
    full, sft = stages.values()
    readout = index(t("readout_runs", panel="novel"), *key)
    check(full.keys() == sft.keys() == readout.keys(), "aligned search seeds")
    answer = {k: int(r["full"]) for k, r in full.items()}
    tests = index(t("writer_primary_tests"), "check")
    check(len(tests) == 4, "four primary contrasts")
    for arm, source, field in [
        ("SFT", sft, "full"),
        ("raw", full, "raw"),
        ("local", full, "local"),
        ("sampled", readout, "final_sampled"),
    ]:
        z = tests[(arm,)]
        ctrl = {k: int(source[k][field]) for k in full}
        check(all(v in (0, 1) for v in ctrl.values()), arm + " hit")
        delta = [v - ctrl[k] for k, v in answer.items()]
        observed = (
            sum(answer.values()),
            sum(ctrl.values()),
            delta.count(1),
            delta.count(-1),
        )
        check(
            observed == tuple(int(z[f]) for f in ("full", "control", "wins", "losses")),
            arm + " paired counts",
        )
        check(
            abs(sum(delta) * 100 / len(delta) - float(z["gain"])) < 1e-8,
            arm + " effect",
        )
        print("New vs", arm, "net / wins / losses", sum(delta), *observed[2:])
    # Match distinct writer fields across the independent coverage and training tables.
    for label, stage, field_stage in [
        ("Qwen3-32B", "continued", "guided"),
        ("Qwen3-32B SFT", "sft", "sft"),
    ]:
        writers = index(
            t("writer_questions", model="Qwen3-32B", stage=stage, panel="New"), "id"
        )
        check(len(writers) == 432, "questions in " + stage)
        for r in t("training_fields", model="Qwen3-32B", stage=field_stage):
            group = [v for v in writers.values() if r["family"] in ("all", v["family"])]
            check(len(group) == int(r["questions_x_fits"]), "training denominator")
            for run_key, stat_key in [
                ("parse", "valid"),
                ("draft_match", "before"),
                ("corrected_match", "after"),
                ("raw_hits", "raw"),
                ("full_hits", "full"),
            ]:
                check(total(group, run_key) == int(r[stat_key]), stage + " " + stat_key)
        for arm in ("raw", "full", "local"):
            (res,) = t("selection_summary", panel=label, arm=arm)
            seen = total(stages[label].values(), arm + "_seen")
            hits = total(stages[label].values(), arm)
            check(
                (seen, seen - hits, hits)
                == tuple(
                    int(res[f]) for f in ("contains_optimum", "unselected", "online")
                ),
                stage + " coverage",
            )
            for (qid,), row in writers.items():
                check(
                    sum(
                        int(stages[label][qid, seed][arm])
                        for seed in ("17", "29", "43")
                    )
                    == int(row[arm + "_hits"]),
                    stage + " " + arm,
                )


def audit_selection(t):
    cross = index(
        t("selection_limits_by_run", writer="Qwen3-32B"), "panel", "id", "seed"
    )
    for panel, n, q, groups in [
        ("New", 1296, 432, 432),
        ("Paired", 864, 288, 72),
        ("Named", 900, 300, 300),
    ]:
        rec = [row for (p, _, _), row in cross.items() if p == panel]
        check(
            len(rec) == n
            and len({r["id"] for r in rec}) == q
            and len({r["cluster"] for r in rec}) == groups,
            panel,
        )
        check(
            Counter(r["seed"] for r in rec) == dict.fromkeys(["17", "29", "43"], q),
            "seeds",
        )
        for row in rec:
            for arm in ("raw", "local", "full"):
                check(0 <= int(row[arm]) <= int(row[arm + "_seen"]) <= 1, "hit subset")
            check(0 <= int(row["late"]) <= int(row["raw_seen"]), "late subset")
        full = total(rec, "full")
        for ctrl, ceiling in [("late", "raw_seen"), ("local", "local_seen")]:
            wins = [row for row in rec if int(row["full"]) > int(row[ctrl])]
            losses = sum(int(row["full"]) < int(row[ctrl]) for row in rec)
            impossible = sum(int(row[ceiling]) == 0 for row in wins)
            (summary,) = t(
                "selection_limits", panel=panel, model="Qwen3-32B", control=ctrl
            )
            expected = (
                full,
                total(rec, ctrl),
                total(rec, ceiling),
                len(wins),
                losses,
                impossible,
            )
            names = (
                "early_hit",
                "control_hit",
                "ceiling",
                "wins",
                "losses",
                "impossible_to_select",
            )
            check(expected == tuple(int(summary[k]) for k in names), "selector ceiling")
            check(full - total(rec, ctrl) == len(wins) - losses, "paired gain")
        print(
            panel,
            "runs",
            n,
            "draft / late / early / local ceiling",
            *(total(rec, k) for k in ("raw", "late", "full", "local_seen")),
        )
        if panel == "Named":
            continue
        strict = index(t("charged_trajectories", panel=panel.lower()), "id", "seed")
        check(len(strict) == n, "paid points")
        for row in rec:
            b = strict[(row["id"], row["seed"])]
            for arm in ("raw", "local", "full"):
                check(
                    row[arm] == b[arm + "_online"]
                    and row[arm + "_seen"] == b[arm + "_oracle"],
                    "charged comparison",
                )
            check(b["raw_corrected"] == row["late"], "charged late")
        for arm in ("greedy", "coin", "full"):
            (a,) = t("charged_summary", panel=panel.lower(), arm=arm)
            check(
                int(a["hits"]) == total(strict.values(), arm + "_online"),
                "transition control",
            )


def audit_programs(t):
    writers = index(
        t("writer_questions", model="Qwen3-32B", stage="continued", panel="New"), "id"
    )
    check(len(writers) == 432, "programs")
    ctl = index(
        t("selection_limits_by_run", writer="Qwen3-32B", panel="New"), "id", "seed"
    )
    order = index(t("readout_runs", panel="novel"), "id", "seed")
    check(set(order) == set(ctl), "readout alignment")
    for key, v in ctl.items():
        check(order[key]["final_conditional"] == v["full"], "same chain")
    for (qid,), v in writers.items():
        rows = [ctl[qid, s] for s in ("17", "29", "43")]
        for arm in ("raw", "local", "full"):
            check(total(rows, arm) == int(v[arm + "_hits"]), "main arm")
    for stage in ("before", "after"):
        records = index(t("exact_sets", stage=stage), "id")
        check(records.keys() == writers.keys(), "optimum sets")
        for r in records.values():
            a, b, g = (
                int(r[k])
                for k in ("program_optima", "intersection", "optimal_decisions")
            )
            check(0 <= b <= min(a, g) and g > 0, "set counts")
            status = (
                "invalid"
                if a == 0
                else "all" if a == b else "none" if b == 0 else "mixed"
            )
            check(
                status == r["case"] and int(r["equal"]) == int(a == b == g),
                "exact class",
            )
        print(
            stage,
            "guaranteed / attainable",
            sum(r["case"] == "all" for r in records.values()),
            sum(int(r["intersection"]) > 0 for r in records.values()),
        )
    solvers = defaultdict(list)
    for row in t("solver_runs"):
        solvers[row["form"], row["solver"]].append(row)
    check(len(solvers) == 24, "classical solver policies")
    for z in t("solver_summary"):
        group = solvers[z["form"], z["solver"]]
        check(len(index(group, "id", "seed")) == int(z["completed"]), "solver calls")
        check(
            total(group, "hit") == int(z["hits"])
            and total(group, "feasible") == int(z["feasible"]),
            "solver outcome",
        )
    for panel in ("Follow-32B", "Follow-4B"):
        choices = list(t("capacity_choices", panel=panel))
        check(len(index(choices, "id", "search_seed")) == 864, "capacity controls")
        for row in choices:
            for base in ("ga", "tabu"):
                if row["routed"] == "1":
                    check(
                        row[base + "_same"] == row["structural"],
                        "identical routed answer indicator",
                    )
                else:
                    check(
                        row[base + "_same"] == row[base]
                        and row["structural"] == row["guided"],
                        "outside switch",
                    )
        print(
            panel,
            "guided / GA / tabu",
            *(total(choices, k) for k in ("structural", "ga_same", "tabu_same")),
        )


def question_charge(route, group):
    """Return the final turn and the full input/output cost of a question."""
    expected = {
        "short_notes": ("calculations", "answer"),
        "two_turn": ("calculations", "answer"),
    }.get(route, (route,))
    turns = sorted(group, key=lambda x: int(x["call"]))
    check(tuple(x["operation"] for x in turns) == expected, "answer turns")
    for i, x in enumerate(turns, start=1):
        check(int(x["call"]) == i, "turn number")
        check(
            all(x[k] == turns[0][k] for k in ("id", "family", "valid")),
            "same answer",
        )
        if x["operation"] in ("calculations", "program"):
            check(x["answer_hit"] == x["answer_feasible"] == "", "extra answer")
    if len(turns) == 2:
        # In this chat template the first exchange is repeated on turn two.
        check(
            int(turns[1]["input_tokens"]) >= int(turns[0]["total_tokens"]),
            "missing notes",
        )
    return turns[-1], (total(turns, "input_tokens"), total(turns, "output_tokens"))


def audit_feasibility(t, calls):
    """Rebuild parse, feasibility and hit counts at identical question IDs."""
    charges = {}
    for (stage, route), batch in calls.items():
        groups = defaultdict(list)
        for row in batch:
            groups[row["id"]].append(row)
        charges[stage, route] = {
            q: question_charge(route, group) for q, group in groups.items()
        }
    writers = {}
    for stage, route in calls:
        if route == "program":
            actual = "continued" if stage == "fresh" else stage
            writers[stage] = index(
                t("writer_questions", panel="New", stage=actual, model="Qwen3-32B"),
                "id",
            )
    usage = index(t("token_usage"), "stage", "route", "solver")
    check({k[:2] for k in usage} == set(charges), "usage coverage")
    for (stage, route, solver), row in usage.items():
        n = 3 if solver and solver != "highs" else 1
        check((route == "program") == bool(solver), "solver label")
        check(int(row["trials"]) == n * 432, "outcome denominator")
        parsed = feasible = hits = 0
        items = charges[stage, route]
        if solver:
            check(len(writers[stage]) == len(items) == 432, "writer size")
        for q, (answer, cost) in items.items():
            valid = int(answer["valid"])
            if solver:
                w = writers[stage][q,]
                check(
                    (w["family"], int(w["parse"]), int(w["input"]), int(w["output"]))
                    == (answer["family"], valid, *cost),
                    "charged program",
                )
                f, h = int(w[solver + "_feasible"]), int(w[solver + "_hits"])
            else:
                f, h = int(answer["answer_feasible"]), int(answer["answer_hit"])
            check(0 <= h <= f <= n * valid <= n, "outcome nesting")
            parsed += valid
            feasible += f
            hits += h
        check(
            (parsed, feasible, hits)
            == (
                int(row["parsed_per_432"]),
                int(row["feasible"]),
                int(row["successes"]),
            ),
            "parsed, feasible, optimal",
        )
        for count, key in ((feasible, "feasible_pct"), (hits, "rate_pct")):
            check(abs(100 * count / (432 * n) - float(row[key])) < 0.0001, key)

    for row in t("token_pairs"):
        q = row["id"]
        answer, direct = charges["base", row["baseline"]][q]
        writer = writers["base"][q,]
        _, program = charges["base", "program"][q]
        check(answer["family"] == writer["family"] == row["family"], "paired family")
        for prefix, cost in (("baseline", direct), ("program", program)):
            check(
                (*cost, sum(cost))
                == tuple(int(row[prefix + k]) for k in ("_input", "_output", "_total")),
                "paired charge",
            )
        check(sum(direct) - sum(program) == int(row["saved_tokens"]), "savings")
        check(
            row["answer_valid"] == answer["valid"]
            and row["program_valid"] == writer["parse"]
            and row["baseline_feasible"] == answer["answer_feasible"]
            and row["baseline_hit"] == answer["answer_hit"]
            and row["program_guided_feasible_of_3"] == writer["full_feasible"]
            and row["program_guided_hits_of_3"] == writer["full_hits"]
            and row["program_highs_feasible"] == writer["highs_feasible"]
            and row["program_highs_hit"] == writer["highs_hits"],
            "paired outcomes",
        )
    print("Verified", len(usage), "parse / feasibility / optimality rows")


def audit_tokens(t):
    calls = defaultdict(list)
    for row in t("token_calls"):
        check(
            int(row["total_tokens"])
            == int(row["input_tokens"]) + int(row["output_tokens"]),
            "token sum",
        )
        calls[row["model_tag"], row["route"]].append(row)
    if "parsed_per_432" in next(t("token_usage")):
        audit_feasibility(t, calls)
    spend = {}
    for row in t("token_usage"):
        key = row["stage"], row["route"]
        batch = calls[key]
        check(
            len(index(batch, "id", "call")) == len(batch) == int(row["calls"]), "calls"
        )
        check(
            len({v["id"] for v in batch}) == int(row["questions"]) == 432,
            "cost denominator",
        )
        for k in ("input_tokens", "output_tokens", "total_tokens"):
            check(total(batch, k) == int(row[k]), k)
        spend[key] = int(row["total_tokens"])
        if int(row["successes"]):
            expected = spend[key] * int(row["trials"]) / 432 / int(row["successes"])
            check(
                abs(float(row["tokens_per_hit"]) - expected) < 0.0001,
                "tokens per optimum",
            )
    for route in ("direct", "revision", "short_notes", "two_turn"):
        paired = list(t("token_pairs", baseline=route))
        check(len(index(paired, "id")) == 432, "direct answer alignment")
        check(
            total(paired, "baseline_total") == spend["base", route],
            "answer token count",
        )
        check(
            total(paired, "program_total") == spend["base", "program"],
            "program token count",
        )
        for solver, k in (
            ("full", "program_guided_hits_of_3"),
            ("highs", "program_highs_hit"),
        ):
            (z,) = t("answer_tests", direct=route, solver=solver)
            check(
                int(z["direct_success"]) == total(paired, "baseline_hit")
                and int(z["program_success"]) == total(paired, k),
                "paired direct hits",
            )
    z = list(t("token_ablation_pairs", stage="continued", model="Qwen3-32B"))
    check(
        len(index(z, "id")) == 432
        and total(z, "input_tokens") + total(z, "output_tokens")
        == spend["fresh", "program"],
        "continued accounting",
    )
    if "parsed_per_432" in next(t("token_usage")):
        notes = calls["base", "two_turn"]
        first = total((r for r in notes if r["call"] == "1"), "input_tokens")
        output = total(notes, "output_tokens")
        program = spend["base", "program"]
        guided = total(
            t("token_pairs", baseline="two_turn"), "program_guided_hits_of_3"
        )
        answers = total((r for r in notes if r["call"] == "2"), "answer_hit")
        check(
            (first, output) == (112006, 674579)
            and round(100 * (program / (first + output) - 1), 2) == 7.10,
            "waived second input",
        )
        reread = total((r for r in notes if r["call"] == "2"), "input_tokens")
        check(
            reread == 792177
            and first + output + reread == spend["base", "two_turn"]
            and round(100 * (program - first - output) / reread, 2) == 7.05
            and round((first + output) / answers) == 30253,
            "cost with discounted second input",
        )
        check(
            round(program * 3 / guided) == 4946
            and round(spend["base", "two_turn"] / answers) == 60722,
            "base token yield",
        )
    per_call = 1 - spend["base", "program"] / spend["base", "two_turn"]
    per_hit = 1 - total(z, "draft_local_hits") / total(z, "feedback_guided_hits")
    print(
        f"Base vs long notes {per_call:.2%} less text. Continued writer, fixed text {per_hit:.2%} lower cost per optimum."
    )


def audit_decision(call, ref, row):
    """Independently check all arithmetic for a returned binary decision."""
    for key in ("n", "graph", "family"):
        check(call[key] == ref[key], "paired reference")
    for key in ("graph", "template", "family", "parsed", "eligible"):
        check(call[key] == row[key], "paired question")
    check(row["target"] == ref["optimum"], "target")
    check(row["seed"] in ("17", "29", "43"), "search seed")
    feasible, seen, hit = (int(row[x]) for x in ("feasible", "seen", "hit"))
    check(0 <= hit <= feasible <= 1 and hit <= seen <= 1, "decision indicators")
    check(seen - hit == int(row["missed"]), "missed")
    if not int(call["parsed"]):
        check(
            not row["solution_int"]
            and not row["cardinality"]
            and not (seen or feasible),
            "unparsed",
        )
        return
    x = int(row["solution_int"])
    check(0 <= x < 1 << int(call["n"]), "solution range")
    count = x.bit_count()
    check(count == int(row["cardinality"]), "cardinality")
    check(hit == int(feasible and count == int(row["target"])), "true payoff")


def audit_semantic(t):
    calls = index(t("semantic_judgments"), "id")
    refs = index(t("paired_reference_checks", study="127"), "id")
    check(calls.keys() == refs.keys(), "frozen references")
    check(
        sorted(Counter(r["template"] for r in calls.values()).values()) == [12] * 12,
        "wording balance",
    )
    check(
        len(index(calls.values(), "graph", "family")) == 144,
        "one task per graph and family",
    )
    for call in calls.values():
        check(call["family"] in ("MVC", "MDS"), "two requests")
        eligible = int(call["eligible"])
        check(0 <= eligible <= int(call["parsed"]) <= 1, "filter")
        check(
            int(call["structural_extra_input"])
            == int(call["structural_extra_output"])
            == 0,
            "baseline tokens",
        )
        for k in ("witness", "direct"):
            check(
                int(call[k + "_extra_output"]) == eligible
                and (int(call[k + "_extra_input"]) > 0) == bool(eligible),
                "one extra token",
            )
            if not eligible:
                check(
                    call[k + "_match"] == call["structural_match"]
                    and not call[k + "_answer"],
                    "ineligible query",
                )
                continue
            labels = ("Yes", "No") if k == "witness" else ("A", "B")
            logits = tuple(float(call[k + "_logit_" + s]) for s in labels)
            check(
                call[k + "_answer"] == labels[int(logits[1] > logits[0])],
                "class decision",
            )
        if eligible:
            check(
                call["omitted"] in ("1", "2") and call["reversed"] in ("0", "1"),
                "distinguishing decision",
            )
            pair_ok = call["omitted"] == "1"
            for k, cond in (
                ("witness", (call["witness_answer"] == "Yes") == pair_ok),
                ("direct", (call["direct_answer"] == "A") != (call["reversed"] == "1")),
            ):
                check(
                    call[k + "_choice"] == ("pair" if cond else "star"),
                    "decoded judgment",
                )
    positions = {}
    check(
        len(calls) == 144 and len({r["graph"] for r in calls.values()}) == 72,
        "paired judgments",
    )
    for arm in ("structural", "witness", "direct", "late"):
        paths = list(t("semantic_decisions", arm=arm))
        positions[arm] = index(paths, "id", "seed")
        check(len(positions[arm]) == 432, "semantic paths")
        for k, row in positions[arm].items():
            audit_decision(calls[(k[0],)], refs[(k[0],)], row)
            base = positions["structural"][k]
            if arm == "late":
                check(row["seen"] == base["seen"], "late must use the same archive")
            if not int(row["eligible"]):
                check(row["solution_int"] == base["solution_int"], "unchanged decision")
        (sums,) = t("semantic_totals", task="all", arm=arm)
        for key, k in (("hit", "hits"), ("seen", "covered"), ("feasible", "feasible")):
            check(total(paths, key) == int(sums[k]), "semantic " + k)
        k = "witness" if arm == "late" else arm
        extra = total(calls.values(), k + "_extra_input") + total(
            calls.values(), k + "_extra_output"
        )
        cost = total(calls.values(), "input") + total(calls.values(), "output") + extra
        check(cost == int(sums["total_tokens"]), "extra tokens")
        check(
            total(calls.values(), k + "_match") == int(sums["match"]), "exact program"
        )
        check(total(calls.values(), "eligible") == int(sums["eligible"]), "filter size")
        check(
            total(paths, "seen") == total(paths, "missed") + total(paths, "hit"),
            "misses",
        )
        print("Semantic", arm, "hits / extra tokens", sums["hits"], extra)
    for test in t("semantic_contrasts"):
        other = test["comparator"]
        if test["metric"] == "match":
            v = [
                int(r["witness_match"]) - int(r[other + "_match"])
                for r in calls.values()
            ]
        else:
            v = [
                int(r["hit"]) - int(positions[other][k]["hit"])
                for k, r in positions["witness"].items()
            ]
        check(
            (v.count(1), v.count(-1)) == (int(test["wins"]), int(test["losses"])),
            "semantic discordance",
        )
        check(
            abs(100 * sum(v) / len(v) - float(test["delta_pp"])) < 1e-7,
            "semantic estimate",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    tables = Tables(parser.parse_args().path)
    try:
        if "cut_example.csv" in tables.manifest:
            audit_example(tables)
        audit_primary(tables)
        audit_selection(tables)
        audit_programs(tables)
        audit_tokens(tables)
        audit_semantic(tables)
        if "new_requests.csv" in tables.manifest:
            from .questions import audit as question_audit

            question_audit(tables)
        if "rank_decisions.csv" in tables.manifest:
            from .ranks import audit as rank_audit

            rank_audit(tables)
        if "field_paths.csv" in tables.manifest:
            from .faces import audit as face_audit

            face_audit(tables)
        if any(k.startswith("order_") for k in tables.manifest):
            from .order import audit as order_audit

            order_audit(tables)
        if any(k.startswith("prospective_") for k in tables.manifest):
            from .cuts import audit as cut_audit

            cut_audit(tables)
        print("Verified", len(tables.manifest), "CSV files")
    finally:
        tables.close()


if __name__ == "__main__":
    main()
