"""Post-hoc diagnostics of a frozen replay. No model or threshold selection."""

import json
from math import comb

import numpy as np
from qihc.experiment_runtime.storage import digest, load, save, worker_lock
from .control import SRC, OUT, fit, probs
from .shared import version, RESULTS

SOURCE = RESULTS / "E005-1.23_sampler_transfer"


def ranking(pos, neg):
    """AUC conditional on one arm uniquely hitting. Resample NLCO cases within label."""
    if not pos or not neg:
        raise ValueError("missing action class")
    delta = np.subtract.outer(pos, neg)
    table = (delta > 0) + (delta == 0) * 0.5
    rng = np.random.default_rng(17)
    i = rng.integers(len(pos), size=(5000, len(pos), 1))
    j = rng.integers(len(neg), size=(5000, 1, len(neg)))
    auc = table[i, j].mean(axis=(1, 2))
    return dict(auc=float(table.mean()), ci=np.quantile(auc, [0.025, 0.975]).tolist())


def attribution(cases, ds, report):
    rows = [
        load(SOURCE / "scored" / ds / (c["id"] + ".json"))
        for c in cases
        if c["dataset"] == ds
    ]
    out = {}
    for m in ("pbit", "sa", "pt"):
        ref = report["factorial"]["groups"][ds + "/" + m]
        for p in ("raw", "repaired"):
            key = f"{m}/{p}/17"
            arms = [
                [r["scores"][r["models"][a]][key] for a in ("anchor", "champion")]
                for r in rows
            ]
            stats = {}
            for valid in (True, False):
                pairs = [(a, b) for a, b in arms if bool(a["valid"]) == valid]
                stats[str(valid)] = dict(
                    n=len(pairs),
                    after_valid=sum(int(b["valid"]) for a, b in pairs),
                    gain=sum(int(b["hit"] > a["hit"]) for a, b in pairs),
                    loss=sum(int(b["hit"] < a["hit"]) for a, b in pairs),
                )
            diff = ref["feedback" if p == "raw" else "feedback_given_repair"]
            if (
                sum(r["gain"] for r in stats.values()),
                sum(r["loss"] for r in stats.values()),
            ) != (diff["gained"], diff["lost"]):
                raise ValueError("gain/loss mismatch")
            out[m + "/" + p] = stats
    return out


def exact(g, l):
    n = g + l
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(g, l) + 1)) / (2**n))


def audit():
    if (
        digest(OUT / "report.json")
        != "c9df935e3cebf73e3c13f034e6fe9c7d33288c0f1626c3150e3f7fa657fe7483"
    ):
        raise ValueError("wrong primary replay")
    ref = load(OUT / "report.json")
    if (
        digest(OUT / "policy.json") != ref["policy_sha"]
        or digest(SOURCE / "report.json") != ref["factorial"]["source"]
    ):
        raise ValueError("replay inputs changed")
    for f, h in load(SRC / "manifest.json")["files"].items():
        if digest(SRC / f) != h:
            raise ValueError("source changed")
    cases = load(SRC / "cases.json")
    policies = load(OUT / "policy.json")["actions"]
    q = load(SRC / "queries.json")
    ends = load(SRC / "outcomes.json")
    pooled = probs("pooled", "trained")
    ridge = fit(load(SRC / "train.json"))
    auc = {}
    sign = {}
    for m in ("pbit", "sa", "pt"):
        key = "nlco/" + m
        vals = ref["factorial"]["groups"][key]
        sign[key] = {
            k: exact(v["gained"], v["lost"])
            for k, v in vals.items()
            if k not in ("hits", "interaction")
        }
        for name, score in (("pooled", pooled.__getitem__), ("ridge", ridge)):
            pos, neg = [], []
            cut = ref["calibration"][name]["threshold"]
            for k, p in policies.items():
                ds, _, arm, method, s = json.loads(k)
                if not p or (ds, arm, method, s) != ("nlco", "champion", m, 17):
                    continue
                x = score(q[k])
                if int(x >= cut) != p[name]:
                    raise ValueError("action not reproduced")
                a, b = ends[k]
                if a["hit"] != b["hit"]:
                    (pos if b["hit"] else neg).append(x)
            auc[m + "/" + name] = dict(
                repair_only=len(pos),
                continue_only=len(neg),
                repair_correct=sum(int(x >= cut) for x in pos),
                continue_correct=sum(int(x < cut) for x in neg),
                **ranking(pos, neg),
            )
    save(
        OUT / "audit.json",
        dict(
            experiment="E005-1.32",
            code=version(),
            parent=digest(OUT / "report.json"),
            ranking=auc,
            exact_sign=sign,
            initial_valid={ds: attribution(cases, ds, ref) for ds in ("nlco", "dcp")},
        ),
    )
    print("COMPLETE", digest(OUT / "audit.json"))


if __name__ == "__main__":
    with worker_lock(OUT / "run.lock"):
        audit()
