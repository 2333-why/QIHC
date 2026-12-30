"""Validate rank certificates using all true decision masks in the supplement."""

from collections import Counter, defaultdict
from .verify import check, index


def pair(row, prefix):
    a, b = row[prefix + "_violation"], row[prefix + "_signed_cost"]
    check(bool(a) == bool(b), "complete rank")
    if not a:
        return None
    check(int(a) >= 0, "nonnegative violation")
    return int(a), int(b)


def state(target, returned, hit):
    if returned is None:
        check(not hit and target is None, "invalid parse")
        return "invalid"
    check(target is not None, "defined threshold")
    if hit:
        check(returned >= target, "lower bound for original optima")
        return "hit"
    if returned == target:
        return "equal"
    return "strict" if returned < target else "open"


def audit(t):
    goals = defaultdict(set)
    for r in t("rank_optima"):
        group = goals[(r["panel"], r["id"])]
        code = int(r["solution"])
        check(code not in group, "duplicate optimum")
        group.add(code)
    check(len(goals) == 1020 and sum(map(len, goals.values())) == 16040, "optima")
    traces = index(t("selection_limits_by_run"), "panel", "writer", "fit", "id", "seed")
    check(len(traces) == 12240, "aligned archive count")
    paths = {}
    counts = defaultdict(Counter)
    checkpoints = {}
    certified = 0
    for r in t("rank_decisions"):
        key = tuple(r[k] for k in ("panel", "writer", "fit", "id", "seed"))
        old = traces[key]
        good = goals[r["panel"], r["id"]]
        arm = r["arm"]
        ident = (*key, arm)
        check(
            arm in ("raw", "full", "late", "local") and ident not in paths, "rank key"
        )
        check(
            len(good) == int(r["optima"])
            and min(good) >= 0
            and max(good) < 1 << int(r["n"]),
            "mask set",
        )
        hit = int(bool(r["solution"]) and int(r["solution"]) in good)
        check(hit == int(r["hit"]) == int(old[arm]), "original optimum membership")
        seen = int(r["seen"])
        check(
            seen == int(old[("raw" if arm == "late" else arm) + "_seen"]),
            "unchanged visibility",
        )
        target, returned, best, available = (
            pair(r, x) for x in ("target", "returned", "best", "best_true_seen")
        )
        same = key[:4] + ("draft" if arm == "raw" else "corrected",)
        check(checkpoints.setdefault(same, target) == target, "common threshold")
        category = state(target, returned, hit)
        check(
            category == r["state"] and bool(r["solution"]) == (returned is not None),
            "rank category",
        )
        check(bool(seen) == (available is not None), "visible minimum")
        if available is not None:
            check(available >= target and available >= best, "visible bounds")
            if hit:
                check(available <= returned, "optimum in archive")
        if category == "invalid":
            check(best is None and not seen, "invalid archive")
        else:
            check(returned >= best, "best in archive")
            if arm in ("raw", "full") and r["parallel_program"] == "1":
                check(best == returned, "conditional record")
                certified += 1
            if arm == "late":
                check(best == returned, "reranking minimum")
            if r["exact"] == "1":
                check(category in ("hit", "open"), "aligned program")
        paths[ident] = category
        for task in ("all", r["family"]):
            c = counts[key[:3] + (task, arm)]
            c["n"] += 1
            c[category] += 1
            c["seen"] += seen
            c["missed"] += seen - hit
            c["nonminimal"] += int(returned != best)
            if category == "strict":
                c["strict_row"] += int(returned[0] < target[0])
            if seen and not hit:
                c["mis_" + category] += 1
    check(len(paths) == 4 * len(traces), "record count")
    recorded = index(t("rank_counts"), "panel", "writer", "fit", "task", "arm")
    check(counts.keys() == recorded.keys(), "rank summary coverage")
    for key, row in recorded.items():
        for field in (
            "n",
            "hit",
            "invalid",
            "strict",
            "equal",
            "open",
            "strict_row",
            "seen",
            "missed",
            "mis_open",
            "mis_strict",
            "mis_equal",
            "nonminimal",
        ):
            check(int(row[field]) == counts[key][field], "rank counts " + field)
    pairs = Counter()
    for key in traces:
        panel, writer, fit, cid, seed = key
        other = ["raw", "local", "late"]
        if writer == "Qwen3-32B" and panel in ("New", "Named"):
            other.append("SFT")
        for ctrl in other:
            a = paths[
                (
                    (panel, "Qwen3-32B SFT", fit, cid, seed, "full")
                    if ctrl == "SFT"
                    else (*key, ctrl)
                )
            ]
            pairs[panel, writer, fit, ctrl, a, paths[(*key, "full")]] += 1
    changes = index(
        t("rank_transitions"), "panel", "writer", "fit", "from_arm", "before", "after"
    )
    check(
        pairs == {k: int(v["count"]) for k, v in changes.items()}, "state transitions"
    )
    print(
        "Verified ranks for",
        len(paths),
        "positions,",
        certified,
        "parallel archive minima",
    )
    for p in ("New", "Paired", "Named"):
        a = counts[p, "Qwen3-32B", "17", "all", "full"]
        print(
            p,
            "hit / invalid / ahead / tie / behind",
            *(a[k] for k in ("hit", "invalid", "strict", "equal", "open")),
        )
