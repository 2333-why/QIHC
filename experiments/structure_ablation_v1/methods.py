"""Source-only editing and paired neighborhood search. No reference model access."""

import json
from itertools import combinations
import numpy as np
from qihc.modeling.active_protocol_v2 import compact, parse_model
from qihc.modeling.protocol import load_object
from qihc.generic.bounded import objective, violations
from qihc.experiment_runtime.pbit_control import seed
from experiments.paper_v1.sampling import pairs


def js(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def source(c):
    return (
        "Problem:\n"
        + c["question"]
        + "\nVariable indices in order: "
        + js(c["variable_names"])
    )


def evidence(m, cid):
    # Matched number of examples and identical multiset of outcomes in both arms.
    xs = []
    for a, b in pairs(m, cid, "pbit"):
        if a not in xs:
            xs.append(a)
        if b not in xs:
            xs.append(b)
        if len(xs) >= 4:
            break
    xs = xs[:4]
    rows = []
    for x in xs:
        v = violations(m, x)
        rows.append(
            dict(
                cost=float(objective(m, x)),
                violations=float(sum(v)),
                failed=[
                    r["id"]
                    for r, t in zip(m["constraints"] + m["logic"], v[1:])
                    if t > 0
                ][:4],
            )
        )
    return {
        name: [dict(x=x, **r) for x, r in zip(xs, rr)]
        for name, rr in [("true", rows), ("shuffle", rows[1:] + rows[:1])]
    }


def edit_prompt(c, m, examples):
    return (
        source(c)
        + "\nDraft with sparse zero-based coefficient maps: "
        + js(compact(m))
        + "\nDiagnostic assignments and draft outcomes (fallible, NOT original answers): "
        + js(examples)
        + """
Audit the draft against the PROBLEM. Check entity incidence, signs, units, objective and feasibility. A violated draft row alone is no reason to edit it. Check whether the outcomes actually follow from the text. Return only a JSON object. If the draft is correct or uncertain return {}. Otherwise give a minimal correction supported by the problem. Optional keys: "rows" (up to 12 complete replacement or new rows, same id replaces), "drop" (list of row ids to delete), "objective" (complete replacement). Row format {"id":"r","a":{"0":1},"op":"le","rhs":1}, op le/ge/eq. Objective format {"sense":"max","linear":{"0":1},"quadratic":[]}. Integers only. Do not change variable domains or logic."""
    )


def edit(c, m, text):
    obj = load_object(text)
    if not isinstance(obj, dict) or set(obj) - {"rows", "drop", "objective"}:
        raise ValueError("format")
    rows = obj.get("rows", [])
    drop = obj.get("drop", [])
    if (
        not isinstance(rows, list)
        or not isinstance(drop, list)
        or len(rows) + len(drop) > 12
    ):
        raise ValueError("edit size")
    z = compact(m)
    byid = {r["id"]: r for r in z["constraints"]}
    keys = [r["id"] for r in rows] + drop
    if len(keys) != len(set(keys)) or not set(drop) <= set(byid):
        raise ValueError("row id")
    for key in drop:
        del byid[key]
    for r in rows:
        byid[r["id"]] = r
    z["constraints"] = list(byid.values())
    if "objective" in obj:
        z["objective"] = obj["objective"]
    if z == compact(m):
        return m
    res = parse_model(js({"model": z}), c)
    if res["variables"] != m["variables"] or res["logic"] != m["logic"]:
        raise ValueError("domain")
    return res


def revise(c, m, examples, ask, rank):
    raw = ask(edit_prompt(c, m, examples))
    try:
        new = edit(c, m, raw)
    except (
        KeyError,
        ValueError,
        TypeError,
        IndexError,
        AttributeError,
        OverflowError,
        RecursionError,
    ) as e:
        return dict(action="invalid", raw=raw, error=str(e)[:180], model=m)
    if new == m:
        return dict(action="keep", raw=raw, model=m)
    prompt = (
        source(c)
        + "\nWhich formulation better matches the original problem? Compare constraints, objective, and index mappings. Reply with the single digit 0 or 1.\n"
    )
    scores = [
        rank(prompt + "0: " + js(compact(a)) + "\n1: " + js(compact(b)), 2)
        for a, b in [(m, new), (new, m)]
    ]
    ok = all(scores) and scores[0][1] > scores[0][0] and scores[1][0] > scores[1][1]
    return dict(
        action="accepted" if ok else "rejected",
        raw=raw,
        model=new if ok else m,
        candidate=new,
        scores=scores,
    )


def shortlist(m, x):
    free = [i for i, v in enumerate(m["variables"]) if v["lower"] < v["upper"]]
    weights = np.zeros((len(x), len(x)))
    for r in m["constraints"]:
        a = np.asarray(r["a"])
        active = r["op"] == "eq" or a @ x == r["rhs"]
        ix = np.flatnonzero(a)
        weights[np.ix_(ix, ix)] += (1 + 3 * active) / max(1, len(ix))
    for i, j, w in m["objective"]["quadratic"]:
        if w:
            weights[i, j] += 2
    order = sorted(combinations(free, 2), key=lambda ij: -weights[ij])
    if len(order) <= 8:
        return order
    return order[:5] + [order[i] for i in np.linspace(5, len(order) - 1, 3, dtype=int)]


def choose(c, m, x, rank, s):
    choices = shortlist(m, x)
    if len(choices) < 2:
        return dict(rule=choices, llm=choices, shuffle=choices, status="no_choice")
    rng = np.random.default_rng(seed(c["id"], s, "pair_order"))
    idx = rng.permutation(len(choices)).tolist()
    header = (
        source(c)
        + "\nPredicted model: "
        + js(compact(m))
        + "\nCurrent assignment: "
        + js(x)
        + "\nWhich variable pair should move together to improve the objective while restoring or preserving feasibility? Use the problem structure. Return only the digit indexing the most promising pair.\n"
    )
    scores = np.zeros(len(idx))
    for order in [idx, idx[::-1]]:
        logits = rank(
            header + js({i: choices[j] for i, j in enumerate(order)}), len(idx)
        )
        if logits is None:
            return dict(
                rule=choices[:2],
                llm=choices[:2],
                shuffle=choices[:2],
                status="overflow",
            )
        scores[order] += logits
    # Ties follow the same active-row ordering as the heuristic.
    best = np.argsort(-scores, kind="stable")[: min(2, len(idx) - 1)].tolist()
    shift = int(rng.integers(1, len(idx)))
    return dict(
        rule=choices[: len(best)],
        llm=[choices[i] for i in best],
        shuffle=[choices[(i + shift) % len(idx)] for i in best],
        status="ranked",
        options=choices,
        logits=scores.tolist(),
    )


def guided(m, x, selected, cid, s):
    """Eight batches of 32. The first 8 challengers use the selected subspace."""
    if not selected:
        return x, 0
    rng = np.random.default_rng(seed(cid, s, "pair_move"))
    lo = np.array([v["lower"] for v in m["variables"]])
    hi = np.array([v["upper"] for v in m["variables"]])
    free = np.flatnonzero(lo < hi)
    sign = 1 if m["objective"]["sense"] == "min" else -1
    x = np.array(x, dtype=int)
    for t in range(8):
        batch = np.tile(x, (32, 1))
        for k in range(1, 32):
            if k <= 8:
                ij = list(selected[((k - 1) // 4) % len(selected)])
                step = 1 if t % 2 == 0 else max(1, 2 ** ((t + 1) // 2))
                if len(selected) == 1 and k > 4:
                    step *= 2
                batch[k, ij] += (
                    np.array([(1 if (k - 1) & 1 else -1), (1 if (k - 1) & 2 else -1)])
                    * step
                )
            else:
                ij = rng.choice(free, size=1 + k % 2, replace=False)
                delta = rng.choice([-1, 1], size=len(ij))
                delta[x[ij] == lo[ij]] = 1
                delta[x[ij] == hi[ij]] = -1
                batch[k, ij] += delta
        batch = np.clip(batch, lo, hi)
        idx = np.lexsort(
            (
                np.arange(32),
                sign * objective(m, batch),
                violations(m, batch).sum(axis=1),
            )
        )[0]
        x = batch[idx]
    return x.tolist(), 256
