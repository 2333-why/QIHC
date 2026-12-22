"""Compile strictly local alternatives before asking a source-only judge."""

from copy import deepcopy
import numpy as np
from qihc.generic.bounded import validate, violations, objective
from qihc.modeling.active_protocol_v2 import compact
from experiments.structure_ablation_v1.methods import js, source


def answer(m, q):
    x, y = q["x"], q["y"]
    if y is None:
        return int(violations(m, x).sum() == 0)
    if any(violations(m, z).sum() > 0 for z in (x, y)):
        return None
    sign = 1 if m["objective"]["sense"] == "min" else -1
    return int(sign * objective(m, x) < sign * objective(m, y))


def propose(r):
    a, b = r["a"], r["b"]
    if not r["questions"] or a["variables"] != b["variables"]:
        return
    # Only edit the violated rows of a witnessed disagreement.
    drop = set()
    add = set()
    obj = False
    for q in r["questions"]:
        if q["y"] is not None:
            obj = True
            continue
        left = not q["left"]
        m = a if left else b
        v = violations(m, q["x"])[1 : 1 + len(m["constraints"])]
        (drop if left else add).update(int(i) for i in np.flatnonzero(v))
    if len(drop) + len(add) > 12 or not (drop or add or obj):
        return
    new = deepcopy(a)
    new["constraints"] = [v for i, v in enumerate(new["constraints"]) if i not in drop]
    ids = {v["id"] for v in new["constraints"] + new["logic"]}
    for i in sorted(add):
        name = "local_" + str(i)
        while name in ids:
            name += "_"
        ids.add(name)
        new["constraints"].append(dict(b["constraints"][i], id=name))
    if obj:
        new["objective"] = deepcopy(b["objective"])
    validate(new)
    cards = []
    for q in r["questions"]:
        u, w = answer(a, q), answer(new, q)
        if None not in (u, w) and u != w:
            cards.append(dict(x=q["x"], y=q["y"], answers=[u, w]))
    if not cards:
        return

    def fragment(m, idx):
        z = compact(m)
        rows = [
            {k: v for k, v in z["constraints"][i].items() if k != "id"} for i in idx
        ]
        return dict(rows=rows, objective=z["objective"] if obj else "unchanged")

    return dict(
        model=new,
        cards=cards,
        options=[fragment(a, sorted(drop)), fragment(b, sorted(add))],
        drop=len(drop),
        add=len(add),
        objective=obj,
    )


def decide(c, p, rank):
    if not p:
        return dict(actions={k: 0 for k in ("text", "real", "swapped")}, logits={})
    values = {}
    for mode in ("text", "real", "swapped"):
        margins = []
        for rev in (False, True):
            cards = []
            if mode != "text":
                for v in p["cards"]:
                    z = v["answers"]
                    cards.append(
                        dict(v, answers=z[::-1] if rev != (mode == "swapped") else z)
                    )
            opts = p["options"][::-1] if rev else p["options"]
            prompt = (
                source(c)
                + "\nWhich local formulation best matches the original? All omitted constraints and domains are identical. Only differing rows and any changed objective are shown. Empty rows means no such restriction. Maps use zero-based indices. Check the predictions independently against the text. Each diagnostic gives predicted answers in option order: 1 yes, 0 no. If y is null, is x feasible? Otherwise is x strictly better than y?\nOptions: "
                + js(opts)
                + "\nDiagnostics: "
                + js(cards)
                + "\nReturn 0 for the first option or 1 for the second."
            )
            z = rank(prompt, 2)
            if z is None:
                margins = []
                break
            margins.append((z[1] - z[0]) * (-1 if rev else 1))
        values[mode] = margins
    return dict(
        actions={k: int(len(v) == 2 and min(v) > 0) for k, v in values.items()},
        logits=values,
    )
