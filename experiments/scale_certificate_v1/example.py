"""Trace the one overlapping witness after both audits, without changing a return."""

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import median

from experiments.scale_transfer_v1.audit import Source, check
from experiments.scale_matched_v1.audit import unique
from .certificate import drafts
from .verify import verify


def forest(data):
    """Eliminate the hub and leaves, then count a forest of lifted trees."""
    linear, edges = data
    n = len(linear)
    neigh = [set() for _ in range(n)]
    for i, j, r in edges:
        check(r == 2, "unit interactions")
        neigh[i].add(j)
        neigh[j].add(i)
    centers = [i for i in range(n) if len(neigh[i]) == n - 1]
    check(len(centers) == 1, "unique hub")
    h = centers[0]
    leaves = {i for i in neigh[h] if len(neigh[i]) == 1}
    check(all(linear[j] == 2 for j in leaves), "leaf reward")
    forced = 2 * len(leaves) - linear[h]
    check(forced > 0, "hub must be zero")
    # Given h=0 each adjacent leaf is 1. Their edges contribute one each.
    remaining = set(neigh[h]) - leaves
    parts = []
    while remaining:
        stack = [min(remaining)]
        group = set()
        while stack:
            i = stack.pop()
            if i not in remaining:
                continue
            remaining.remove(i)
            group.add(i)
            stack.extend(neigh[i] - group)
        pairs = [(i, j) for i, j, _ in edges if i in group and j in group]
        check(len(pairs) == len(group) - 1, "tree")
        choices = []
        for bits in product((0, 1), repeat=len(group)):
            z = dict(zip(sorted(group), bits))
            raw = sum(z[i] * linear[i] for i in group) - 2 * sum(
                z[i] * z[j] for i, j in pairs
            )
            cut = sum(bits) + sum(z[i] != z[j] for i, j in pairs)
            choices.append((raw, cut))
        best = max(x[0] for x in choices)
        counts = [b for a, b in choices if a == best]
        check(min(counts) == max(counts), "invariant cut at any raw optimum")
        parts.append(
            dict(
                vertices=sorted(group),
                coefficients=[linear[j] for j in sorted(group)],
                tree=pairs,
                raw=best,
                ties=len(counts),
                cut=counts[0],
            )
        )
    return dict(
        hub=h,
        field=linear[h],
        leaves=len(leaves),
        forced_by=forced,
        parts=parts,
        raw=2 * len(leaves) + sum(t["raw"] for t in parts),
        cut=len(leaves) + sum(t["cut"] for t in parts),
    )


def explain(src, cert):
    report = verify(src, cert)
    full = list(cert.rows("scale_raw_limits"))
    base = dict(drafts(src))
    wins = {}
    for k in [1, 16, 128, 512, 1024]:
        z = [x for x in full if int(x["copies"]) == k]
        cond = [x for x in z if int(x["cut"]) > int(x["score_only_upper"])]
        check(len(cond) == report[str(k)]["strict"], "same count without stationarity")
        wins[k] = {x["template"] for x in cond}
        d = [int(x["cut"]) - int(x["score_only_upper"]) for x in cond]
        report[str(k)].update(
            min_edges=min(d), median_edges=median(d), max_edges=max(d)
        )
    report["common_expanded"] = sorted(
        set.intersection(*[wins[k] for k in wins if k > 1])
    )
    events = unique(
        src.rows("matched_witnesses"), lambda r: (r["instance"], int(r["seed"]))
    )
    exact = set()
    order = set()
    for row in full:
        if int(row["copies"]) != 1024:
            continue
        key = (row["template"] + "x1024", int(row["seed"]))
        w = events[key]
        check(
            row["decision_key"] == w["decision_key"] and row["cut"] == w["cut"],
            "same return",
        )
        if int(row["cut"]) > int(row["score_only_upper"]):
            exact.add(key)
        if int(row["cut"]) > int(w["upper"]):
            order.add(key)
    check(len(events) == 216 and len(exact & order) == 1, "overlapping records")
    report["intersection"] = dict(
        raw=len(exact),
        orders=len(order),
        both=len(exact & order),
        neither=len(events) - len(exact | order),
    )
    key = next(iter(exact & order))
    t = key[0].split("x")[0]
    w = events[key]
    proof = forest(base[t])
    proof["copies"] = k = 1024
    proof["template"] = t
    proof["seed"] = key[1]
    proof["vertices"] = k * len(base[t][0])
    proof["edges"] = k * len(base[t][1])
    proof["all_raw_optima_cut"] = k * proof["cut"]
    proof["witness"] = {
        q: int(w[q])
        for q in (
            "sweep",
            "lane",
            "width",
            "before_cut",
            "draw_cut",
            "order_cut",
            "unchanged",
            "upper",
            "cut",
        )
    }
    proof["other_methods"] = {
        p["method"]: int(p["cut"])
        for p in src.rows("matched_points")
        if p["instance"] == key[0]
        and int(p["seed"]) == key[1]
        and p["clock"] == "inclusive"
        and p["cap_ms"] == "25"
    }
    check(
        proof["all_raw_optima_cut"]
        == int(
            next(
                row["raw_upper"]
                for row in full
                if row["template"] == t and int(row["copies"]) == 1024
            )
        ),
        "ceiling attained",
    )
    check(proof["other_methods"]["heat"] == int(w["cut"]), "same decision")
    report["example"] = proof
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--certificates", type=Path)
    cli.add_argument("--save", type=Path)
    args = cli.parse_args()
    results = explain(Source(args.evidence), Source(args.certificates or args.evidence))
    out = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    if args.save:
        if args.save.exists():
            check(args.save.read_bytes() == out.encode("utf8"), "output differs")
        else:
            with args.save.open("xb") as f:
                f.write(out.encode("utf8"))
    print(out, end="")
