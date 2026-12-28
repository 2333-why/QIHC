"""Convert visible, ordered identifiers and explicit relations. Abstain on ambiguity."""

import re, json
from experiments.contract_feedback_v1.projection import project


def relations(q, ids):
    mapping = {str(x): i for i, x in enumerate(ids)}
    if len(mapping) != len(ids):
        return []

    def pair(a, b):
        i, j = mapping.get(str(a)), mapping.get(str(b))
        if i is not None and j is not None and i != j:
            return tuple(sorted([i, j]))

    groups = []
    for match in re.finditer(r"(?m)^\s*\{", q):
        try:
            z = json.JSONDecoder().raw_decode(q[match.start() :].lstrip())[0]
        except ValueError:
            continue
        if isinstance(z, dict) and isinstance(z.get("edges"), list):
            edges = []
            for v in z["edges"]:
                if not isinstance(v, (dict, list)) or len(v) != 2:
                    break
                p = pair(*(v.values() if isinstance(v, dict) else v))
                if p is None:
                    break
                edges.append(p)
            else:
                if edges:
                    groups.append(edges)
    if not groups:
        current = []
        for line in q.splitlines() + [""]:
            line = line.strip()
            names = re.findall(r"(?<![\w.])[A-Za-z0-9_]+(?!\w)", line)
            hits = [w for w in names if w in mapping]
            p = pair(*hits) if len(hits) == 2 else None
            if p is not None and not line.startswith(("{", '"', "#")):
                current.append(p)
            else:
                if len(current) >= 3:
                    groups.append(current)
                current = []
    if len(groups) != 1 or len(set(groups[0])) != len(groups[0]):
        return []
    return sorted(groups[0])


def adapt(q, m):
    body, mark, suffix = q.rpartition("\nEvaluation output convention:")
    if not m or not mark:
        return m, "none"
    if "denote partition membership (0/1)" in suffix:
        return project("Use binary variables for side labels.", m)
    if "denote vertex selection" not in suffix:
        return m, "none"
    try:
        names = json.JSONDecoder().raw_decode(suffix.split("identifier order: ", 1)[1])[
            0
        ]
    except (ValueError, IndexError):
        return m, "none"
    if not isinstance(names, list) or len(names) != len(m["variables"]):
        return m, "none"
    edges = relations(body, names)
    return project(json.dumps({"undirected edges": edges}), m) if edges else (m, "none")
