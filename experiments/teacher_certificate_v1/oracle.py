"""A finite assignment certificate for every potentially localizable training fragment."""

import numpy as np
from qihc.generic.bounded import violations, objective
from experiments.contract_feedback_v1.archive import require


def missing(m, g):
    def key(c):
        return (tuple(c["a"]), c["op"], c["rhs"])

    present = {key(c) for c in m["constraints"]}
    return [i for i, c in enumerate(g["constraints"]) if key(c) not in present]


def ordered(m, x):
    return objective(m, x) * (1 if m["objective"]["sense"] == "min" else -1)


def discordant(g, m):
    """Return any pair that disagrees in weak order, including a split tie."""
    if len(g) < 2:
        return None
    j = np.argsort(g, kind="stable")
    bad = np.flatnonzero(np.sign(np.diff(g[j])) != np.sign(np.diff(m[j])))
    if not len(bad):
        return None
    i = bad[0]
    return int(j[i]), int(j[i + 1])


def make_order(g, m, x, y):
    def sign(a):
        return int(np.sign(ordered(a, x) - ordered(a, y)))

    return dict(
        kind="objective",
        x=x.tolist(),
        y=y.tolist(),
        gold_order=sign(g),
        model_order=sign(m),
    )


def verify(m, g, card):
    x = np.array(card["x"], dtype=int)
    require(card["x"] == x.tolist() and np.isin(x, [0, 1]).all(), "binary x")
    fa = bool(violations(m, x).sum() == 0)
    fb = bool(violations(g, x).sum() == 0)
    if card["kind"] == "feasibility":
        require(
            fa != fb
            and card["candidate_feasible"] == fa
            and card["correct_feasible"] == fb,
            "feasibility label",
        )
    else:
        y = np.array(card["y"], dtype=int)
        require(card["y"] == y.tolist() and np.isin(y, [0, 1]).all(), "binary y")
        require(
            fa and fb and violations(m, y).sum() + violations(g, y).sum() == 0,
            "objective feasibility",
        )
        require(
            card == make_order(g, m, x, y)
            and card["gold_order"] != card["model_order"],
            "ordering labels",
        )


def first_hits(m, g, cards):
    found = set()
    keep = []
    absent = missing(m, g)
    for i, c in enumerate(cards):
        verify(m, g, c)
        if c["kind"] == "objective" and m["objective"] != g["objective"]:
            k = -1
        elif c["kind"] == "feasibility" and not c["correct_feasible"]:
            v = violations(g, np.asarray(c["x"]))
            idx = [j for j in absent if v[1 + j] > 0]
            if len(idx) != 1:
                continue
            k = idx[0]
        else:
            continue
        if k not in found:
            found.add(k)
            keep.append(i)
    return keep


def oracle(m, g):
    variables = m["variables"]
    require(
        variables == g["variables"] and not m["logic"] and not g["logic"],
        "aligned models",
    )
    n = len(variables)
    require(
        n <= 20 and all((v["lower"], v["upper"]) == (0, 1) for v in variables),
        "binary domain",
    )
    rows = missing(m, g)
    examples = {}
    same = 0
    objective_change = m["objective"] != g["objective"]
    pair = None
    pieces = []
    for start in range(0, 1 << n, 8192):
        ids = np.arange(start, min(1 << n, start + 8192), dtype=np.int64)
        xs = (ids[:, None] >> np.arange(n)) & 1
        good = violations(m, xs).sum(1) == 0
        v = violations(g, xs)[:, 1:]
        jointly = good & (v.sum(1) == 0)
        same += int(jointly.sum())
        if rows:
            a = v[:, rows] > 0
            ok = good & (a.sum(1) == 1)
            if np.any(ok):
                row_id = np.argmax(a[ok], axis=1)
                r, j = np.unique(row_id, return_index=True)
                picks = xs[ok][j]
                for h, x in zip(r, picks, strict=True):
                    examples.setdefault(
                        rows[h],
                        dict(
                            kind="feasibility",
                            x=x.tolist(),
                            candidate_feasible=True,
                            correct_feasible=False,
                        ),
                    )
        if objective_change and jointly.any():
            z = xs[jointly]
            pieces.append((ids[jointly], ordered(g, z), ordered(m, z)))
    if pieces:
        ids, fg, fm = [np.concatenate(z) for z in zip(*pieces, strict=True)]
        pair = discordant(fg, fm)
        if pair is not None:
            x, y = (ids[list(pair), None] >> np.arange(n)) & 1
            examples[-1] = make_order(g, m, x, y)
    cards = [examples[k] for k in sorted(examples)]
    for c in cards:
        verify(m, g, c)
    return dict(
        total=1 << n,
        both=same,
        possible=rows + ([-1] if objective_change else []),
        reachable=sorted(examples),
        cards=cards,
    )
