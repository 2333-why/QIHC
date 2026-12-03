"""Sparse row edits and paired local witnesses around heat-bath samples."""

import json
import numpy as np
from experiments.pbit_stack_v1.feedback import sample_states
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import objective, violations
from qihc.modeling.active_protocol_v2 import compact, model_prompt, parse_model
from qihc.modeling.protocol import load_object


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def row_diff(old, new):
    """The smallest contiguous replacement after stripping the common ends."""
    begin = 0
    while begin < min(len(old), len(new)) and old[begin] == new[begin]:
        begin += 1
    end = 0
    while end < min(len(old), len(new)) - begin and old[-end - 1] == new[-end - 1]:
        end += 1
    return dict(at=begin, drop=len(old) - end - begin, rows=new[begin : len(new) - end])


def target_edit(old, new):
    a, b = compact(old), compact(new)
    if a["variables"] != b["variables"]:
        raise ValueError("Incompatible domains")
    changes = {}
    for k in ("objective", "constraints", "logic"):
        if a[k] != b[k]:
            changes[k] = b[k] if k == "objective" else row_diff(a[k], b[k])
    return dump(dict(change=changes))


def decode(text, c, old):
    obj = load_object(text)
    if old is None:
        if set(obj) != {"model"}:
            raise ValueError("Expected full model")
        return parse_model(text, c)
    change = obj.get("change")
    if (
        set(obj) != {"change"}
        or not isinstance(change, dict)
        or set(change) - {"objective", "constraints", "logic"}
    ):
        raise ValueError("Expected change envelope with legal blocks")
    full = compact(old)
    for k, v in change.items():
        if k == "objective":
            full[k] = v
            continue
        if not isinstance(v, dict) or set(v) != {"at", "drop", "rows"}:
            raise ValueError("Expected one row interval")
        i, n, rows = v["at"], v["drop"], v["rows"]
        if (
            type(i) != int
            or type(n) != int
            or not isinstance(rows, list)
            or min(i, n) < 0
            or i + n > len(full[k])
        ):
            raise ValueError("Invalid row interval")
        full[k][i : i + n] = rows
    result = parse_model(dump(dict(model=full)), c)
    if result["variables"] != old["variables"]:
        raise ValueError("Variables changed")
    return result


def probe(m, cid):
    starts = sample_states(m, seed(cid, "row_probe"), 12)
    rng = np.random.default_rng(seed(cid, "neighbors"))
    bounds = m["variables"]
    free = [i for i, v in enumerate(bounds) if v["lower"] != v["upper"]]
    options = []
    for x in starts:
        moves = []
        for i in rng.permutation(free)[:12]:
            for d in (-1, 1):
                z = list(x)
                z[i] += d
                if bounds[i]["lower"] <= z[i] <= bounds[i]["upper"]:
                    moves.append(z)
        xs = np.asarray([x, *moves])
        r = violations(m, xs)
        f = objective(m, xs)
        # Prioritize one-coordinate transitions that cross a constraint boundary.
        j = max(
            range(1, len(xs)),
            key=lambda j: (
                int(np.count_nonzero((r[0] > 0) != (r[j] > 0))),
                abs(f[0] - f[j]),
            ),
            default=0,
        )
        options.append(
            (
                int(np.count_nonzero((r[0] > 0) != (r[j] > 0))),
                xs[0].tolist(),
                xs[j].tolist(),
            )
        )
    options.sort(key=lambda item: -item[0])
    pairs = [(a, b) for _, a, b in options[:6]]
    return pairs


def edit_prompt(c, m, pairs, error=None):
    head = model_prompt(c)
    if m is None:
        return (
            head
            + "\nRepair the unparseable draft. Return a complete model. Parser: "
            + str(error or "Incomplete model")[:400]
        )
    xs = [x for pair in pairs for x in pair]
    r = violations(m, np.asarray(xs))
    f = objective(m, np.asarray(xs))
    names = ["domain"] + [z["id"] for k in ("constraints", "logic") for z in m[k]]
    obs = [
        dict(
            x=x,
            obj=float(v),
            viol={names[i]: float(rr[i]) for i in np.argsort(-rr)[:3] if rr[i] > 0},
        )
        for x, v, rr in zip(xs, f, r)
    ]
    return (
        head
        + '\nAudit the draft against ORIGINAL. Consecutive observations form a sampled point and a neighbor. Return only {"change":{}} to keep, or change any of objective (complete objective), constraints or logic (each a single {"at":zero-based start,"drop":row count,"rows":[replacement rows]}). Insert with drop 0, delete with empty rows. Preserve variables. DRAFT AND OBSERVATIONS:\n'
        + dump(dict(draft=compact(m), observations=obs))
    )


def propose(c, base, ask):
    old = base["model"]
    msg = edit_prompt(
        c, old, probe(old, c["id"]) if old is not None else [], base.get("error")
    )
    request = msg
    for i in range(2):
        text = ask(request, seed(c["id"], "row_patch", i))
        try:
            model = decode(text, c, old)
            return dict(
                model=model,
                action="keep" if model == old else "candidate_ready",
                retry=bool(i),
            )
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            OverflowError,
            AttributeError,
        ) as exc:
            request = (
                msg
                + "\nPrevious response failed: "
                + str(exc)[:200]
                + ". Return valid JSON."
            )
    return dict(model=old, action="patch_parse_error", retry=True)
