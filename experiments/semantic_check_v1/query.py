"""Derive a query from the written model and the input. Never read a task id or label."""

from copy import deepcopy
import json
from qihc.generic.bounded import validate


def distinguish(n, edges):
    """Return a minimum deletion from the all-selected assignment, or prove equivalence."""
    adj = [set() for _ in range(n)]
    for i, j in edges:
        if not 0 <= i < j < n or j in adj[i]:
            raise ValueError("expected distinct undirected edges")
        adj[i].add(j)
        adj[j].add(i)
    for i, a in enumerate(adj):
        if not a:
            return [i]
    for i, j in sorted(edges):
        if min(len(adj[i]), len(adj[j])) >= 2:
            return [i, j]
    return []


def supports(n, edges):
    pair = [tuple(e) for e in edges]
    star = [{i} for i in range(n)]
    for i, j in pair:
        star[i].add(j)
        star[j].add(i)
    return {"pair": pair, "star": [tuple(sorted(a)) for a in star]}


def conditional(question, m):
    """Both hypotheses must be structurally plausible. Leave other programs alone."""
    if not m or m["logic"] or not m["constraints"]:
        return None
    if any(
        (x["lower"], x["upper"], x["name"]) != (0, 1, f"x{i}")
        for i, x in enumerate(m["variables"])
    ):
        return None
    lines = question.splitlines()
    if len(lines) != 3 or "membership (1 means selected)" not in lines[1]:
        return None
    obj = json.loads(lines[2])
    if set(obj) != {"undirected edges"}:
        return None
    edges = obj["undirected edges"]
    n = len(m["variables"])
    rows = m["constraints"]
    if any(
        (r["op"], r["rhs"]) != ("ge", 1) or any(x not in (0, 1) for x in r["a"])
        for r in rows
    ):
        return None
    off = distinguish(n, edges)
    if not off:
        return None
    sets = supports(n, edges)
    actual = sorted(tuple(i for i, x in enumerate(r["a"]) if x) for r in rows)
    match = [k for k, z in sets.items() if sorted(z) == actual]
    if len(match) != 1:
        return None
    good = [k for k, z in sets.items() if all(set(r).difference(off) for r in z)]
    if len(good) != 1:
        raise ValueError("expected a single feasible expansion")
    return dict(off=off, current=match[0], accepts=good[0], options=sets)


def ask(text, plan, swap):
    """The summaries are sufficient to label the particular feasible set witness."""
    off = plan["off"]
    if len(off) == 1:
        facts = (
            f"Every vertex is selected except vertex {off[0]}. "
            "That vertex has no links to any other vertex."
        )
    else:
        facts = (
            f"Every vertex is selected except vertices {off[0]} and {off[1]}. "
            "The two unselected vertices are directly linked to each other. "
            "Each is also directly linked to at least one selected vertex."
        )
    first = "At least one endpoint of every link must be selected."
    second = "Every vertex must be selected or have a selected neighbor."
    if swap:
        first, second = second, first
    return dict(
        witness=(
            f"Request\n{text}\n\nCandidate selection\n{facts}\n\n"
            "Does the selection satisfy every constraint of the request? "
            "Ignore whether it is optimal. Answer Yes or No."
        ),
        direct=(
            f"Request\n{text}\n\n"
            f"A. {first}\nB. {second}\n\n"
            "Which constraint expresses the request? Answer A or B."
        ),
    )


def choose(mode, answer, plan, swap):
    if mode == "witness" and answer in ("Yes", "No"):
        return (
            plan["accepts"]
            if answer == "Yes"
            else {"pair": "star", "star": "pair"}[plan["accepts"]]
        )
    if mode == "direct" and answer in ("A", "B"):
        return "star" if ((answer == "B") != bool(swap)) else "pair"
    raise ValueError("unrecognized decision")


def change(m, plan, k):
    if k == plan["current"]:
        return m
    n = len(m["variables"])
    y = deepcopy(m)
    y["constraints"] = [
        dict(id=f"slot_{i}", a=[int(j in s) for j in range(n)], op="ge", rhs=1)
        for i, s in enumerate(plan["options"][k])
    ]
    return validate(y)
