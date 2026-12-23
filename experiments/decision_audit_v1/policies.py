"""Predeclared replay policies. No reference scores enter these functions."""

from collections import Counter
import numpy as np
from experiments.local_probes_v1 import control, feedback
from experiments.witness_lns_v1.study import fingerprint
from experiments.feedback_routing_v1.policy import MENU
from qihc.experiment_runtime.pbit_control import seed


def agreement(frozen, trained):
    keys = ("witness", "text", "swapped")
    return {k: int(bool(frozen[k] and trained[k])) for k in keys}


def vote(r, models):
    p = r["proposal"]
    if not p:
        return dict(use=0, reverse=0, support=0, oppose=0)
    # One vote per distinct additional formulation. Do not recycle either source.
    seen = [fingerprint(r["a"]), fingerprint(r["b"]), fingerprint(p["model"])]
    votes = Counter()
    for m in models:
        if m is None or m["variables"] != r["a"]["variables"]:
            continue
        k = fingerprint(m)
        if k in seen:
            continue
        seen.append(k)
        delta = 0
        for q in p["cards"]:
            v = feedback.answer(m, q)
            if v is not None:
                delta += 1 if v == q["answers"][1] else -1
        votes[np.sign(delta)] += 1
    a, b = votes[1], votes[-1]
    return dict(
        use=int(a >= 2 and a > b), reverse=int(b >= 2 and b > a), support=a, oppose=b
    )


def restrict(record, cid, s):
    if not record or record["status"] != "ranked":
        return dict.fromkeys(["select", "flip", "coin"], "fixed")
    z = record["logits"]
    d = z[MENU.index("split")] - z[MENU.index("fixed")]

    def arm(t):
        return "split" if t else "fixed"

    return dict(select=arm(d > 0), flip=arm(d < 0), coin=arm(seed(cid, s, "144") % 2))


def schedule(first):
    # Retain a shared exploitation phase and common random numbers across arms.
    return [first, first, 1, 0, 1, 0]


def staged(r, s, d):
    p = r["pilots"].get(str(s))
    if p is None:
        return {}
    ops = dict(d["actions"], local=0)
    ends = {}
    m = r["a"]
    cid = r["case"]["id"]
    for first in set(ops.values()):
        x = p["start"]
        for t, j in enumerate(schedule(first), 1):
            x, _ = control.batch(m, x, cid, s, j, t, 32)
        ends[first] = x
    return {k: ends[j] for k, j in ops.items()}
