"""Solve the original synthetic requests again from the released inputs.

The graph solver eliminates binary variables, keeping every maximizing
alternative at each boundary. The knapsack solver uses remaining capacity.
Neither procedure is given a target value, an optimum mask, or a draft.
"""

from collections import Counter, defaultdict
from functools import lru_cache
import json

from .verify import check, index
from .feedback import corrected as expected_feedback


def bits(mask):
    while mask:
        b = mask & -mask
        yield b
        mask ^= b


def subsets(mask):
    x = mask
    while x:
        yield x
        x = (x - 1) & mask
    yield 0


def pack(weights, values, limit):
    @lru_cache(None)
    def score(i, room):
        if i == 0:
            return 0
        j = i - 1
        best = score(j, room)
        if weights[j] <= room:
            best = max(best, values[j] + score(j, room - weights[j]))
        return best

    def visit(i, room, mask):
        if i == 0:
            yield mask
            return
        j, best = i - 1, score(i, room)
        if best == score(j, room):
            yield from visit(j, room, mask)
        if weights[j] <= room and best == values[j] + score(j, room - weights[j]):
            yield from visit(j, room - weights[j], mask | (1 << j))

    return set(visit(len(weights), limit, 0))


def eliminate(n, factors):
    """Max-sum elimination on integer masks with a minimum-width heuristic."""
    todo = (1 << n) - 1
    order = []
    while todo:
        scopes = {bit: bit for bit in bits(todo)}
        for scope, _ in factors:
            for bit in bits(scope):
                scopes[bit] |= scope
        bit = min(scopes, key=lambda b: scopes[b].bit_count())
        boundary = scopes[bit] ^ bit
        block = [(s, t) for s, t in factors if bit & s]
        factors = [(s, t) for s, t in factors if not bit & s]
        best, choices = {}, {}
        for x in subsets(boundary):
            a = sum(t[x & s] for s, t in block)
            b = sum(t[(x | bit) & s] for s, t in block)
            best[x] = max(a, b)
            choices[x] = (0, bit) if a == b else ((bit,) if b > a else (0,))
        if boundary:
            factors.append((boundary, best))
        order.append((boundary, choices))
        todo ^= bit
    masks = [0]
    for boundary, choices in reversed(order):
        masks = [x | y for x in masks for y in choices[x & boundary]]
    return set(masks)


def solve(family, n, payload):
    if family == "KP":
        return pack(payload["weights"], payload["values"], payload["capacity"])
    pairs = payload["nonedges" if family == "MCP" else "undirected edges"]
    factors, closed = [], [1 << i for i in range(n)]
    # The range of an unweighted cardinality objective is n. There is
    # always a feasible solution, so losing n+1 dominates every possible gain.
    bad = -(n + 1)
    for i, j in pairs:
        check(0 <= i < j < n, "pair indices")
        u, v = 1 << i, 1 << j
        closed[i] |= v
        closed[j] |= u
        if family == "MDS":
            continue
        if family == "MAXCUT":
            scores = {0: 0, u: 1, v: 1, u | v: 0}
        elif family == "MVC":
            scores = {0: bad, u: 0, v: 0, u | v: 0}
        else:
            check(family in ("MIS", "MCP"), "independence task")
            scores = {0: 0, u: 0, v: 0, u | v: bad}
        factors.append((u | v, scores))
    if family == "MDS":
        for s in closed:
            factors.append((s, {x: 0 if x else bad for x in subsets(s)}))
    if family != "MAXCUT":
        sign = -1 if family in ("MVC", "MDS") else 1
        factors.extend((b, {0: 0, b: sign}) for b in bits((1 << n) - 1))
    return eliminate(n, factors)


def payload_of(question):
    (data,) = [
        json.loads(line) for line in question.splitlines() if line.startswith("{")
    ]
    return data


def incidence(family, n, data):
    """Build the listed incidences and the canonical full binary formulation."""
    cols = [(f"x{i}", 0, 1) for i in range(n)]
    terms = []
    if family == "KP":
        return (
            cols,
            "max",
            data["values"],
            terms,
            [(data["weights"], "le", data["capacity"])],
            [],
        )
    pairs = data["nonedges" if family == "MCP" else "undirected edges"]
    if family == "MAXCUT":
        degree = [0] * n
        for i, j in pairs:
            degree[i] += 1
            degree[j] += 1
            terms.append([i, j, -2])
        return cols, "max", degree, sorted(terms), [], []
    if family == "MDS":
        groups = [{i} for i in range(n)]
        for i, j in pairs:
            groups[i].add(j)
            groups[j].add(i)
    else:
        groups = pairs
    small = family in ("MVC", "MDS")
    rows = [
        ([int(i in group) for i in range(n)], "ge" if small else "le", 1)
        for group in groups
    ]
    return cols, "min" if small else "max", [1] * n, terms, sorted(rows), []


def fields(model):
    if not model:
        return None
    cols = [(v["name"], v["lower"], v["upper"]) for v in model["variables"]]
    o = model["objective"]
    rows = [(c["a"], c["op"], c["rhs"]) for c in model["constraints"]]
    return (
        cols,
        o["sense"],
        o["linear"],
        sorted(o["quadratic"]),
        sorted(rows),
        model["logic"],
    )


def logic(expr, x):
    if "var" in expr:
        return x[expr["var"]] == 1
    vals = [logic(v, x) for v in expr["args"]]
    op = expr["op"]
    if op == "and":
        return all(vals)
    if op == "or":
        return any(vals)
    if op == "not":
        return not vals[0]
    a, b = vals
    if op == "implies":
        return not a or b
    check(op == "iff", "logical operator")
    return a == b


def rank(spec, x):
    cols, sense, weights, quadratic, rows, conditions = spec
    check(len(x) == len(cols) and all(a in (0, 1) for a in x), "binary rank input")
    v = sum(max(0, l - a, a - h) for a, (_, l, h) in zip(x, cols))
    on = [i for i, a in enumerate(x) if a]
    for coeff, op, rhs in rows:
        d = sum(coeff[i] for i in on) - rhs
        v += abs(d) if op == "eq" else max(0, d if op == "le" else -d)
    v += sum(not logic(row["expr"], x) for row in conditions)
    val = sum(weights[i] for i in on) + sum(c for i, j, c in quadratic if x[i] and x[j])
    return v, val if sense == "min" else -val


def digits(mask, n):
    return [(mask >> i) & 1 for i in range(n)]


def mask_of(x):
    return sum(int(v) << i for i, v in enumerate(x))


def result(x, original, optima):
    if x is None or len(x) != len(original[0]) or any(v not in (0, 1) for v in x):
        return 0, 0
    feasible = int(rank(original, x)[0] == 0)
    return feasible, int(mask_of(x) in optima)


def validate_inputs(rows, goals, writers):
    originals = {}
    for (q,), p in rows.items():
        w = writers[q, "continued"]
        family, n = w["family"], int(w["n"])
        check(n == int(p["n"]) and n in (15, 21, 27), "request dimension")
        check(p["question"] in p["program"], "program request")
        short = p["question"].replace(" Return the maximization objective.", "")
        check(
            all(short in p[k] for k in ("direct", "notes", "revision")),
            "answer request",
        )
        data = payload_of(p["question"])
        found = solve(family, n, data)
        check(found == goals[q], "complete optimum set " + q)
        original = incidence(family, n, data)
        best = {rank(original, digits(m, n)) for m in found}
        check(len(best) == 1 and next(iter(best))[0] == 0, "reference value")
        originals[q] = original
    check(len(goals) == len(originals) == 432, "test requests")
    print(
        "Re-solved",
        len(rows),
        "New questions,",
        sum(map(len, goals.values())),
        "optimal decisions",
    )
    return originals


def validate_ranks(t, programs, solutions, goals):
    from .ranks import pair

    tags = {"Qwen3-32B": "fresh", "Qwen3-32B SFT": "sft"}
    limits = {}
    nchecked = 0
    for r in t("rank_decisions", panel="New"):
        if r["writer"] not in tags:
            continue
        q, stage, arm, n = r["id"], tags[r["writer"]], r["arm"], int(r["n"])
        draft, corrected = programs[q, stage]
        spec = draft if arm == "raw" else corrected
        mode = q, stage, arm == "raw"
        if mode not in limits:
            limits[mode] = (
                None
                if spec is None
                else min(rank(spec, digits(x, n)) for x in goals[q])
            )
        check(limits[mode] == pair(r, "target"), "attainable score " + q)
        mask = int(r["solution"]) if r["solution"] else None
        if arm != "late":
            vals = json.loads(solutions[q, stage][arm])
            x = vals[(17, 29, 43).index(int(r["seed"]))]
            check((None if x is None else mask_of(x)) == mask, "returned vector " + q)
        value = rank(spec, digits(mask, n)) if mask is not None else None
        check(value == pair(r, "returned"), "returned score " + q)
        nchecked += 1
    check(nchecked == 2 * 432 * 4 * 3, "New rank panel")
    print(
        "Recomputed", nchecked, "decision scores and", len(limits), "threshold entries"
    )


def audit(t):
    verify_graphs(t)
    rows = index(t("new_requests"), "id")
    returns = index(t("new_returns"), "id", "stage")
    data = index(t("new_programs"), "id", "stage")
    check(len(returns) == 1728 and returns.keys() == data.keys(), "decision coverage")
    writers = index(
        t("writer_questions", panel="New", model="Qwen3-32B"), "id", "stage"
    )
    goals = defaultdict(set)
    for r in t("rank_optima", panel="New"):
        goals[r["id"]].add(int(r["solution"]))
    originals = validate_inputs(rows, goals, writers)
    programs = {}
    n = 0
    for (q, stage), r in returns.items():
        w = writers[q, "continued" if stage == "fresh" else stage]
        p = data[q, stage]
        draft = fields(json.loads(p["draft"]))
        after = fields(json.loads(p["corrected"])) if p["corrected"] else draft
        check(
            expected_feedback(rows[q,]["question"], draft) == (p["rule"], after),
            "feedback " + q,
        )
        programs[q, stage] = draft, after
        original = originals[q]
        check((draft is not None) == int(w["parse"]) and p["rule"] == w["rule"], "rule")
        check((draft == original) == int(w["draft_match"]), "original fields " + q)
        check((after == original) == int(w["corrected_match"]), "corrected fields " + q)
        for arm in (
            "full",
            "local",
            "raw",
            "raw_local",
            "sampled",
            "metropolis",
            "displaced",
            "highs",
            "highs_raw",
        ):
            raw = json.loads(r[arm])
            exact = arm.startswith("highs")
            block = [raw] if exact else raw
            check(len(block) == (1 if exact else 3), "search seed count")
            scores = [result(x, original, goals[q]) for x in block]
            for i, k in enumerate(("_feasible", "_hits")):
                check(
                    sum(s[i] for s in scores) == int(w[arm + k]),
                    "return " + arm + k + " " + q,
                )
            n += len(block)
    validate_ranks(t, programs, returns, goals)
    print("Re-scored", n, "program decisions under original constraints")
    common = Counter()
    direct_count = 0
    initial = Counter()
    for call in t("token_calls"):
        q, stage, route = call["id"], call["model_tag"], call["route"]
        r = returns[q, stage]
        if route == "program":
            continue
        if route in ("short_notes", "two_turn"):
            slot = "_first_input" if call["call"] == "1" else "_second_input"
            check(r[route + slot] == call["input_tokens"], "re-tokenized turn")
        if call["operation"] == "calculations":
            continue
        x = json.loads(r[route])
        f, h = result(x, originals[q], goals[q])
        check(int(call["valid"]) == (x is not None), "parsed answer")
        check(
            f == int(call["answer_feasible"]) and h == int(call["answer_hit"]),
            "answer score",
        )
        if route == "short_notes":
            for y in json.loads(r["full"]):
                fy, hy = result(y, originals[q], goals[q])
                common.update(both=f * fy, guided=hy * f, notes=h * fy, total=hy - h)
        if route == "revision":
            a, b = result(json.loads(r["first_revision"]), originals[q], goals[q])
            initial.update(feasible=a, hits=b)
        direct_count += 1
    check(
        common == Counter(both=449, guided=295, notes=12, total=493),
        "common feasibility",
    )
    print(
        "Feasible for both",
        common["both"],
        "guided / notes hits",
        common["guided"],
        common["notes"],
    )
    check(direct_count == 2592 and initial["hits"] == 13, "answer coverage")
    print(
        "Re-scored",
        direct_count,
        "final answers,",
        initial["hits"],
        "initial revision hits",
    )


def verify_graphs(t):
    """Score semantic vectors and check the source of each winning cut."""
    refs = list(t("paired_reference_checks"))
    if "adjacency_masks" not in refs[0]:
        return
    if "order_reference_checks.csv" in t.manifest:
        refs.extend(t("order_reference_checks"))
    graph = {}
    targets = {}
    for r in refs:
        q, n = r["id"], int(r["n"])
        adj = list(map(int, r["adjacency_masks"].split()))
        check(len(adj) == n and all(0 <= z < 1 << n for z in adj), "adjacency format")
        check(
            all((adj[i] >> i) & 1 == 0 for i in range(n))
            and all(
                adj[i] >> j & 1 == adj[j] >> i & 1 for i in range(n) for j in range(i)
            ),
            "simple undirected graph",
        )
        check(sum(z.bit_count() for z in adj) == 2 * int(r["edges"]), "number of edges")
        key = r["study"], r["graph"]
        check(graph.setdefault(key, adj) == adj, "one graph per request group")
        check(q not in targets, "unique request")
        targets[q] = (adj, r["family"], int(r["optimum"]), int(r["number_of_optima"]))

    def score(q, x):
        adj, family, _, _ = targets[q]
        check(0 <= x < 1 << len(adj), "graph mask")
        touched = 0
        crossing = 0
        for i, row in enumerate(adj):
            if x >> i & 1:
                touched |= row
                crossing += (row & ~x).bit_count()
            elif family == "MVC" and row & ~x:
                return None
        if family == "MDS" and (touched | x) != (1 << len(adj)) - 1:
            return None
        if family == "MIS" and touched & x:
            return None
        return crossing if family == "MAXCUT" else x.bit_count()

    for name in ("semantic_decisions", "order_decisions"):
        if name + ".csv" not in t.manifest:
            continue
        for d in t(name):
            q = d["id"]
            val = score(q, int(d["solution_int"])) if d["solution_int"] else None
            check(
                (val is not None) == int(d["feasible"])
                and (val == targets[q][2]) == int(d["hit"]),
                "original graph constraints",
            )
    counts = Counter()
    for g in t("rank_optima", panel="Paired"):
        q = g["id"]
        check(score(q, int(g["solution"])) == targets[q][2], "paired optimal value")
        counts[q] += 1
    check(
        len(counts) == 288 and all(n == targets[q][3] for q, n in counts.items()),
        "paired optimum counts",
    )
    for r in t("new_requests"):
        data = payload_of(r["question"])
        if "undirected edges" in data:
            adj = [0] * int(r["n"])
            for i, j in data["undirected edges"]:
                adj[i] |= 1 << j
                adj[j] |= 1 << i
            targets[r["id"]] = (adj, None, None, None)

    for r in t("face_paths"):
        if not r["step"]:
            continue
        adj = targets[r["id"]][0]
        high, low = int(r["high"]), int(r["low"])
        free = high ^ low
        fixed = [i for i in range(len(adj)) if not free >> i & 1]
        cut = sum((adj[i] & ~high).bit_count() for i in fixed if low >> i & 1)
        check(cut == int(r["fixed_edges_cut"]), "fixed cut from graph")
        for j, ones, zeros in zip(
            *[
                list(map(int, r[z].split()))
                for z in ("indices", "one_neighbors", "zero_neighbors")
            ],
            strict=True,
        ):
            check(
                not adj[j] & free
                and (adj[j] & low).bit_count() == ones
                and (adj[j] & ~high).bit_count() == zeros,
                "witness graph boundary",
            )
    print("Validated", len(graph), "paired and semantic graphs and every cut witness")
