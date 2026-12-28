"""Separate public diagnostic. Learn the sign of a pair relation from disjoint supports."""

from collections import Counter
from itertools import combinations
import csv, io, json, re, math
from copy import deepcopy
from functools import lru_cache
from experiments.public_solver_v1.data import ASSETS, bundled_files
from experiments.public_control_v1.prompt import relations
from experiments.public_control_v1.run import inputs
from qihc.generic.bounded import validate


def opening(text):
    return " ".join(text.strip().splitlines()[0].lower().split())


def vector(text):
    ws = re.findall("[a-z]+", text)
    v = Counter(ws + [" ".join(t) for t in zip(ws, ws[1:])])
    z = math.sqrt(sum(x * x for x in v.values()))
    return {k: x / z for k, x in v.items()}


@lru_cache
def support():
    blocked = {c["id"] for c in inputs()}
    files = bundled_files(json.loads((ASSETS / "nlco.lock.json").read_bytes()))
    rows = []
    for data in files.values():
        for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
            if "nlco_" + r["id"] in blocked or r["task_id"] not in ("MIS", "MCP"):
                continue
            x = opening(r["prompt"])
            rows.append((r["task_id"] == "MCP", x, vector(x)))
    if len(rows) != 40 or sum(r[0] for r in rows) != 20:
        raise ValueError("support split")
    return rows


def compatible(text):
    x = opening(text)
    v = vector(x)

    def cosine(label):
        mean = Counter()
        for a, b, vec in support():
            if a == label and b != x:
                mean.update(vec)
        den = math.sqrt(sum(t * t for t in mean.values()))
        return sum(t * mean[k] for k, t in v.items()) / den

    return cosine(True) > cosine(False)


def variants(question, m):
    if not m or m["logic"]:
        return None
    o = m["objective"]
    n = len(m["variables"])
    if o["sense"] != "max" or o["quadratic"] or o["linear"] != [1] * n:
        return None
    if any(
        (v["lower"], v["upper"], v["name"]) != (0, 1, f"x{i}")
        for i, v in enumerate(m["variables"])
    ):
        return None
    rows = m["constraints"]
    if len(rows) < 2 or not all(
        r["op"] == "le" and r["rhs"] == 1 and sum(r["a"]) == 2 and set(r["a"]) <= {0, 1}
        for r in rows
    ):
        return None
    body, _, suffix = question.rpartition("\nEvaluation output convention:")
    if "denote vertex selection" not in suffix:
        return None
    try:
        names = json.JSONDecoder().raw_decode(suffix.split("identifier order: ", 1)[1])[
            0
        ]
    except (IndexError, ValueError):
        return None
    if len(names) != n:
        return None
    edges = set(relations(body, names))
    if not edges:
        return None

    def compose(es):
        z = deepcopy(m)
        z["constraints"] = [
            dict(id=f"r{i}", a=[int(j in e) for j in range(n)], op="le", rhs=1)
            for i, e in enumerate(sorted(es))
        ]
        return validate(z)

    return (
        compose(edges),
        compose(set(combinations(range(n), 2)) - edges),
        compatible(body),
    )
