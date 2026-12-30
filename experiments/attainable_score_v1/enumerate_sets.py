"""List all original optima as binary masks. No predicted model is used here."""

from functools import lru_cache
import json


def bits(x):
    while x:
        b = x & -x
        yield b
        x ^= b


def neighbors(n, edges):
    adj = [0] * n
    for u, v in edges:
        if not 0 <= u < v < n or adj[u] & (1 << v):
            raise ValueError("graph")
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    return adj


def independent(adj, k, avail, chosen=0):
    """Branch on the smallest remaining selected vertex."""
    if not k:
        yield chosen
        return
    while avail.bit_count() >= k:
        b = avail & -avail
        avail ^= b
        yield from independent(adj, k - 1, avail & ~adj[b.bit_length() - 1], chosen | b)


def dominate(closed, k, avail, uncovered, chosen=0):
    """Cover a difficult vertex, branching on its first selected neighbor."""
    if not uncovered:
        if k:
            raise ValueError("smaller dominating set than the reference")
        yield chosen
        return
    if not k or avail.bit_count() < k:
        return
    options = min(
        (closed[b.bit_length() - 1] & avail for b in bits(uncovered)), key=int.bit_count
    )
    for b in bits(options):
        avail ^= b
        yield from dominate(
            closed, k - 1, avail, uncovered & ~closed[b.bit_length() - 1], chosen | b
        )


def cuts(adj, value):
    """Fix one vertex, enumerate the optimal cut and its complement together."""
    n = len(adj)
    universe = (1 << n) - 1
    # Prefer vertices constrained by the current prefix.
    order = []
    assigned = 0
    for i in range(n):
        j = max(
            (v for v in range(n) if not assigned >> v & 1),
            key=lambda v: ((adj[v] & assigned).bit_count(), adj[v].bit_count(), -v),
        )
        order.append((1 << j, adj[j], assigned))
        assigned |= 1 << j
    excess = sum(a.bit_count() for a in adj) // 2 - value

    def visit(i, one, remaining):
        if remaining < 0:
            return
        if i == n:
            if remaining:
                raise ValueError("larger cut than the reference")
            yield one
            yield universe ^ one
            return
        b, linked, prev = order[i]
        contacted = linked & prev
        yield from visit(i + 1, one, remaining - (contacted & ~one).bit_count())
        yield from visit(i + 1, one | b, remaining - (contacted & one).bit_count())

    yield from visit(1, 0, excess)


def knapsack(obj, opt):
    w, p, limit = obj["weights"], obj["values"], obj["capacity"]
    if len(w) != len(p) or any(i <= 0 for i in w):
        raise ValueError("weights")

    @lru_cache(None)
    def highest(i, capacity):
        if not i:
            return 0
        best = highest(i - 1, capacity)
        if w[i - 1] <= capacity:
            best = max(best, p[i - 1] + highest(i - 1, capacity - w[i - 1]))
        return best

    def walk(i, cap, mask):
        if not i:
            yield mask
            return
        best = highest(i, cap)
        j = i - 1
        if highest(j, cap) == best:
            yield from walk(j, cap, mask)
        if w[j] <= cap and p[j] + highest(j, cap - w[j]) == best:
            yield from walk(j, cap - w[j], mask | 1 << j)

    if highest(len(w), limit) != opt:
        raise ValueError("knapsack objective")
    yield from walk(len(w), limit, 0)
    highest.cache_clear()


def cases(n, task, edges, target):
    all_mask = (1 << n) - 1
    adj = neighbors(n, edges)
    if task in ("MCP", "MIS"):
        # For clique, edges are the incompatible pairs from the request.
        yield from independent(adj, target, all_mask)
    elif task == "MVC":
        for x in independent(adj, n - target, all_mask):
            yield x ^ all_mask
    elif task == "MDS":
        yield from dominate(
            [a | 1 << i for i, a in enumerate(adj)], target, all_mask, all_mask
        )
    elif task == "MAXCUT":
        yield from cuts(adj, target)
    else:
        raise ValueError(task)


def enumerate_set(c, ref, named=None):
    n = len(ref["gold"]["variables"])
    value = int(ref["optimum"])
    task = c["family"]
    if named is None:
        obj = json.loads(
            next(l for l in c["question"].splitlines() if l.startswith("{"))
        )
        if task == "KP":
            return sorted(knapsack(obj, value))
        edges = obj["nonedges" if task == "MCP" else "undirected edges"]
    else:
        nn, edge, missing = named(c["question"])
        if nn != n:
            raise ValueError("name ordering")
        edges = sorted(missing if task == "MCP" else edge)
    return sorted(cases(n, task, edges, value))
