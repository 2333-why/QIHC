"""Independent check of structural corrections using only the request and draft.

The original solver aligns incidence rows with a library assignment solver.
This checker uses bit sets and integer dual potentials and checks both sides
of the assignment bound. No task identifier or target model is an input.
"""

from .verify import check


def matching_cost(left, right):
    """Minimum sum of Hamming distances after padding the shorter side."""
    n = max(len(left), len(right))
    a = list(left) + [0] * (n - len(left))
    b = list(right) + [0] * (n - len(right))
    if sorted(a) == sorted(b):
        return 0
    cost = [[(x ^ y).bit_count() for y in b] for x in a]
    # Shortest augmenting paths. Index zero is the root, not an actual row.
    u, v = [0] * (n + 1), [0] * (n + 1)
    owner = [0] * (n + 1)
    for i in range(1, n + 1):
        owner[0] = i
        at = 0
        slack = [float("inf")] * (n + 1)
        via = [0] * (n + 1)
        tree = {0}
        free = set(range(1, n + 1))
        while True:
            row = owner[at]
            column = 0
            for j in free:
                gap = cost[row - 1][j - 1] - u[row] - v[j]
                if gap < slack[j]:
                    slack[j], via[j] = gap, at
                if slack[j] < slack[column]:
                    column = j
            step = slack[column]
            for j in tree:
                u[owner[j]] += step
                v[j] -= step
            for j in free:
                slack[j] -= step
            at = column
            if not owner[at]:
                break
            tree.add(at)
            free.remove(at)
        while at:
            owner[at] = owner[via[at]]
            at = via[at]
    check(sorted(owner[1:]) == list(range(1, n + 1)), "row assignment")
    optimum = sum(cost[owner[j] - 1][j - 1] for j in range(1, n + 1))
    check(optimum == sum(u[1:]) + sum(v[1:]), "assignment duality")
    check(
        all(
            u[i] + v[j] <= cost[i - 1][j - 1]
            for i in range(1, n + 1)
            for j in range(1, n + 1)
        ),
        "assignment feasibility",
    )
    return optimum


def corrected(question, draft):
    """Return the expected change type and canonical formulation."""
    unchanged = ("none", draft)
    if draft is None:
        return unchanged
    cols, sense, linear, terms, rows, logic = draft
    n = len(cols)
    if logic or cols != [(f"x{i}", 0, 1) for i in range(n)]:
        return unchanged
    if "for side labels." in question:
        if rows or not terms or any(i == j for i, j, _ in terms):
            return unchanged
        sums = [0] * n
        for i, j, w in terms:
            sums[i] += w
            sums[j] += w
        factor = 2 if any(c % 2 for c in sums) else 1
        new = [-factor * c // 2 for c in sums]
        scaled = [[i, j, w * factor] for i, j, w in terms]
        if (new, scaled) == (linear, terms):
            return unchanged
        return "sym", (cols, sense, new, scaled, rows, logic)
    if len(rows) < 2 or len({(op, rhs) for _, op, rhs in rows}) != 1:
        return unchanged
    if any(a not in (0, 1) for coeff, _, _ in rows for a in coeff):
        return unchanged
    import json

    lines = [s for s in question.splitlines() if s.startswith("{")]
    if len(lines) != 1:
        return unchanged
    data = json.loads(lines[0])
    if set(data) not in ({"nonedges"}, {"undirected edges"}):
        return unchanged
    original = [sum(a << k for k, a in enumerate(coeff)) for coeff, _, _ in rows]
    edges = next(iter(data.values()))
    if not edges or not any(original):
        return unchanged
    pairs = []
    neighborhoods = [1 << i for i in range(n)]
    for i, j in edges:
        if not 0 <= i < j < n:
            return unchanged
        pairs.append((1 << i) | (1 << j))
        neighborhoods[i] |= 1 << j
        neighborhoods[j] |= 1 << i
    if sorted(original) in (sorted(pairs), sorted(neighborhoods)):
        return unchanged
    a, b = matching_cost(original, pairs), matching_cost(original, neighborhoods)
    if a == b or min(a, b) == 0:
        return unchanged
    mode, target = ("pair", pairs) if a < b else ("star", neighborhoods)
    if 3 * min(a, b) > sum(x.bit_count() for x in original + target):
        return unchanged
    _, op, rhs = rows[0]
    replaced = sorted(([(x >> k) & 1 for k in range(n)], op, rhs) for x in target)
    return mode, (cols, sense, linear, terms, replaced, logic)
