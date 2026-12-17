"""E005-1.32. Fit on old training records, lock decisions before reading test outcomes."""

import json
from collections import defaultdict
import numpy as np
from qihc.experiment_runtime.storage import load, save, digest, worker_lock
from .shared import DEST, RESULTS, version, contrast

SRC = RESULTS / "E005-1.24_trained_sampler"
OUT = DEST / "control"


def state(q):
    return json.loads(q.split("Prefix state:\n", 1)[1])


def features(q):
    x = state(q)
    n = max(1, x["n"])
    return [
        np.log1p(x[k])
        for k in (
            "n",
            "constraints",
            "logic",
            "violated",
            "max_violation",
            "total_violation",
        )
    ] + [
        x["binary"] / n,
        x["active_bounds"] / n,
        float(x["violated"] > 0),
        float(x["sense"] == "max"),
        float(x["solver"] == "pt"),
        float(x["solver"] == "pbit"),
    ]


def fit(train):
    x = np.array([features(r["prompt"]) for r in train])
    y = np.array([r["label"] for r in train])
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1.0e-8] = 1
    x = (x - center) / scale
    x = np.column_stack([np.ones(len(x)), x])
    w = len(y) / (2.0 * np.bincount(y)[y])
    # Weighted ridge on binary outcomes with fixed regularization.
    coeff = np.linalg.solve((x.T * w) @ x + np.eye(x.shape[1]) * 5, (x.T * w) @ y)
    return lambda q: float(np.r_[1, (np.array(features(q)) - center) / scale] @ coeff)


def calibrate(v, y):
    y = np.asarray(y)
    v = np.asarray(v)
    if set(y) != {0, 1}:
        raise ValueError("validation labels missing")

    def acc(t):
        pred = v >= t
        return float(((pred[y == 1]).mean() + (~pred[y == 0]).mean()) / 2)

    # Conservative ties favor fixed repair.
    if not np.all(np.isfinite(v)):
        raise ValueError("nonfinite validation score")
    grid = sorted(
        set([0.0, 0.5, 1.01, np.nextafter(v.max(), np.inf).item(), *v.tolist()])
    )
    t = max(grid, key=acc)
    return dict(threshold=t, balanced_accuracy=acc(t), n=len(y))


def probs(role, name):
    p = {}
    for f in sorted((SRC / "predictions" / role / name).glob("*.json")):
        p.update(load(f))
    return p


def decisions():
    train = load(SRC / "train.json")
    val = load(SRC / "validation.json")
    cases = load(SRC / "cases.json")
    ids = {c["id"] for c in cases}
    if (
        len(ids) != 990
        or len(cases) != 990
        or (len(train), len(val)) != (173, 31)
        or ids & {r["id"] for r in train + val}
    ):
        raise ValueError("cohort")
    ridge = fit(train)
    pooled = probs("pooled", "trained")
    trained = {m: probs(m, "trained") for m in ("pt", "sa", "pbit")}
    frozen = {m: probs(m, "frozen") for m in trained}

    def scores(q):
        m = state(q)["solver"]
        return {
            "pooled": pooled[q],
            "specialist": trained[m][q],
            "frozen": frozen[m][q],
            "ridge": ridge(q),
        }

    validation = [scores(r["prompt"]) for r in val]
    cut = {
        k: calibrate([s[k] for s in validation], [r["label"] for r in val])
        for k in validation[0]
    }
    policies = {}
    for key, q in load(SRC / "queries.json").items():
        if q is None:
            policies[key] = None
            continue
        s = scores(q)
        row = dict(
            raw=0,
            repair=1,
            rule=int(state(q)["violated"] == 0),
            original=int((s["pooled"] or 0) >= 0.5),
        )
        for k, v in s.items():
            row[k] = int(v is None or v >= cut[k]["threshold"])
        policies[key] = row
    return cut, policies


def summary(cases, policies, outcomes, arm, method):
    names = (
        "raw",
        "repair",
        "rule",
        "original",
        "pooled",
        "specialist",
        "frozen",
        "ridge",
    )
    rows = []
    by_seed = defaultdict(list)
    for c in cases:
        for s in (17,) if c["dataset"] == "nlco" else (17, 29, 43):
            key = json.dumps(
                [c["dataset"], c["id"], arm, method, s], separators=(",", ":")
            )
            policy = policies[key]
            a, b = outcomes[key]
            if policy is None and (a["hit"] or b["hit"]):
                raise ValueError("invalid hit")
            hit = [int(a["hit"]), int(b["hit"])]
            r = {n: hit[policy[n]] if policy else 0 for n in names}
            r["oracle"] = max(hit)
            rows.append((policy, r))
            if policy is not None:
                by_seed[s].append(policy)
    reps = len(rows) // len(cases)
    rates = {s: np.mean([p["pooled"] for p in items]) for s, items in by_seed.items()}
    hit = {
        n: np.array([r[n] for p, r in rows]).reshape(-1, reps)
        for n in (*names, "oracle")
    }
    pct = [rates.get(s, 0.0) for s in ([17] if reps == 1 else [17, 29, 43])]
    random_expected = (
        hit["raw"] * (1 - np.array(pct)) + hit["repair"] * np.array(pct)
    ).sum()
    total = {n: int(a.sum()) for n, a in hit.items()}
    repair = {n: sum(p[n] for p, r in rows if p is not None) for n in names}
    avg = {n: a.mean(1) for n, a in hit.items()}
    comp = {
        a + "-" + b: contrast(cases, avg[a], avg[b])
        for a, b in [
            ("pooled", "repair"),
            ("pooled", "raw"),
            ("pooled", "ridge"),
            ("pooled", "frozen"),
            ("rule", "repair"),
            ("ridge", "repair"),
            ("specialist", "repair"),
        ]
    }
    return dict(
        n=len(rows),
        valid=sum(p is not None for p, r in rows),
        hits=total,
        repair_actions=repair,
        random_expected=float(random_expected),
        contrasts=comp,
    )


def factorial(cases):
    """Secondary 2x2 analysis on matched seed 17, before learned routing."""
    src = RESULTS / "E005-1.23_sampler_transfer"
    prior = load(src / "report.json")["groups"]
    results = {}
    for ds in ("nlco", "dcp"):
        subset = [c for c in cases if c["dataset"] == ds]
        rows = [load(src / "scored" / ds / (c["id"] + ".json")) for c in subset]
        for method in ("pbit", "sa", "pt"):
            ref = prior[ds + str(len(rows))][method]["configs"]
            arms = {}
            for arm, policy in (
                ("anchor", "raw"),
                ("champion", "raw"),
                ("anchor", "repaired"),
                ("champion", "repaired"),
            ):
                key = arm + "/" + policy
                a = np.array(
                    [
                        int(
                            r["scores"][r["models"][arm]][f"{method}/{policy}/17"][
                                "hit"
                            ]
                        )
                        for r in rows
                    ]
                )
                if int(a.sum()) != ref[key]["hits"]:
                    raise ValueError("factorial replay mismatch")
                arms[key] = a
            base, fb, repair, both = arms.values()
            results[ds + "/" + method] = dict(
                hits={k: int(v.sum()) for k, v in arms.items()},
                feedback=contrast(subset, fb, base),
                repair=contrast(subset, repair, base),
                feedback_given_repair=contrast(subset, both, repair),
                repair_given_feedback=contrast(subset, both, fb),
                combined=contrast(subset, both, base),
                interaction=contrast(subset, both - repair, fb - base),
            )
    return dict(seed=17, source=digest(src / "report.json"), groups=results)


def main():
    with worker_lock(OUT / "run.lock"):
        manifest = load(SRC / "manifest.json")
        for f, h in manifest["files"].items():
            if digest(SRC / f) != h:
                raise ValueError("input changed: " + f)
        cut, policies = decisions()
        save(OUT / "policy.json", dict(calibration=cut, actions=policies))
        cases = load(SRC / "cases.json")
        outcomes = load(SRC / "outcomes.json")
        prior = load(SRC / "report.json")
        groups = {}
        for ds in ("nlco", "dcp"):
            subset = [c for c in cases if c["dataset"] == ds]
            for a in ("champion", "joint"):
                for m in ("pbit", "sa", "pt"):
                    v = summary(subset, policies, outcomes, a, m)
                    ref = prior["groups"][ds + str(len(subset))][a + "/" + m][
                        "policies"
                    ]
                    for current, old in [
                        ("raw", "raw"),
                        ("repair", "repair"),
                        ("original", "pooled"),
                    ]:
                        if v["hits"][current] != ref[old]["repeat_hits"]:
                            raise ValueError("replay mismatch")
                    groups["/".join([ds, a, m])] = v
        save(
            OUT / "report.json",
            dict(
                experiment="E005-1.32",
                code=version(),
                groups=groups,
                factorial=factorial(cases),
                calibration=cut,
                policy_sha=digest(OUT / "policy.json"),
                parent_sha=digest(SRC / "report.json"),
            ),
        )
        print("COMPLETE", digest(OUT / "report.json"))


if __name__ == "__main__":
    main()
