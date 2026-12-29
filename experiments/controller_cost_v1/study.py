"""Audit real, hidden, and rotated probe costs in the original order."""

from pathlib import Path
import numpy as np

from experiments.blind_transfer_v1.common import (
    BASE,
    digest,
    load,
    require,
    worker_lock,
)
from experiments.blind_transfer_v1.replay import sealed
from experiments.confirm_v1 import common
from experiments.local_probes_v1.control import MODES

OLD = common.run(48)
OUT = BASE / "results/E005-1.118_controller_cost"
MAN = "fa43af7fb09a5e25050ac4b4bda2ed96ecb2635cf2fb76c0ccd958dfbe910159"
FROZEN = "f19c1daa0e67200fc5afb6dd7fd89942252c2507894f9e2e9e404ca860c03d0c"
REPORT = "8e2b94cb77b014995c216ed068496191edb49367379926850df8f0c92d26b7f8"


def ranks(data):
    require(
        tuple(MODES) == ("blind", "real", "swapped") and common.SEEDS == (17, 29, 43),
        "order",
    )
    out = []
    calls = data["calls"]
    j = 0
    for seed, record in zip(common.SEEDS, data["out"], strict=True):
        if record is None or "decision" not in record:
            continue
        for mode in MODES:
            usable = record["decision"]["logits"][mode] is not None
            for variant in (1, 2):
                require(j < len(calls), "missing logit call")
                c = calls[j]
                j += 1
                overflow = c.get("overflow", False)
                require(
                    c["kind"] == "rank"
                    and c["output"] == int(not overflow)
                    and c["input"] > 0
                    and overflow == (c["input"] >= 8192),
                    "rank",
                )
                out.append([mode, seed, variant, c["input"], int(overflow)])
                if overflow:
                    require(not usable, "overflow cannot produce logits")
                    break
            else:
                require(usable, "two successful evaluations must supply scores")
    require(j == len(calls), "unassigned calls")
    return out


def generations(records):
    g = []
    for phase in ("fresh", "compile"):
        for j, item in enumerate(records[phase]["calls"], 1):
            usage = item["usage"]
            x, y = usage["prompt_tokens"], usage["completion_tokens"]
            require(x > 0 and y >= 0, "generation")
            g.append([phase, j, x, y])
    return g


def ratio(shared, increment):
    require(
        np.all(shared >= 0) and np.all(increment >= 0) and shared.sum() > 0, "budget"
    )
    n = len(shared)
    draw = np.random.default_rng(17).integers(0, n, size=(5000, n))
    extra = increment[draw].sum(1)
    v = extra / (extra + shared[draw].sum(1))
    return dict(
        saved=float(increment.sum() / (shared.sum() + increment.sum())),
        ci95=np.quantile(v, [0.025, 0.975]).tolist(),
    )


def summarize(rows):
    counts = {}
    base = np.array([sum(i + o for _, _, i, o in r["generation"]) for r in rows])
    for name in ("fresh", "compile"):
        g = [v for r in rows for v in r["generation"] if v[0] == name]
        counts[name] = dict(
            calls=len(g), inputs=sum(v[2] for v in g), outputs=sum(v[3] for v in g)
        )
    for mode in MODES:
        calls = [v for r in rows for v in r["ranking"] if v[0] == mode]
        token = np.array(
            [
                sum(x for m, _, _, x, b in r["ranking"] if m == mode and not b)
                for r in rows
            ]
        )
        n = sum(1 - v[4] for v in calls)
        counts[mode] = dict(
            forwards=n,
            positions_scored=n,
            overflows=len(calls) - n,
            inputs=int(token.sum()),
            one_seed=ratio(base, token / 3),
            three_seeds=ratio(base, token),
        )
    return counts


def compute():
    require(
        (digest(common.MAN), digest(OLD / "report.json"), digest(OLD / "frozen.json"))
        == (MAN, REPORT, FROZEN),
        "archive identity",
    )
    cases_path = common.OUT / "cases.json"
    require(digest(cases_path) == load(common.MAN)["cases"], "question binding")
    cases = [c for c in load(cases_path) if c["dataset"] == "confirm"]
    ref = load(OLD / "report.json")
    require(
        ref["manifest"] == MAN
        and ref["files"] == FROZEN
        and ref["cases"] == len(cases) == len({c["id"] for c in cases}) == 1200,
        "case count",
    )
    rows = []
    for c, hs in zip(cases, load(OLD / "frozen.json"), strict=True):
        i = c["id"]
        records = {}
        for k in ("fresh", "compile", "route"):
            p = common.OUT / "records" / k / (i + ".json")
            require(digest(p) == hs[k], "output hashes")
            z = load(p)
            require(z["manifest"] == MAN, "original manifest")
            records[k] = z["value"]
        score = load(OLD / "scores" / (i + ".json"))
        require(score["manifest"] == MAN and score["files"] == hs, "score binding")
        rows.append(
            dict(
                id=i,
                family=c["family"],
                ranking=ranks(records["route"]),
                generation=generations(records),
                outcomes={
                    a: [b[0] for b in score["scores"][a]] for a in (*MODES, "rule")
                },
            )
        )
    totals = summarize(rows)
    hits = {a: sum(sum(r["outcomes"][a]) for r in rows) for a in (*MODES, "rule")}
    require(
        all(ref["groups"]["confirm"]["counts"][k][0] == v for k, v in hits.items()),
        "old scores",
    )
    r = sealed(OUT / "rows.json", rows)
    sha = sealed(
        OUT / "report.json",
        dict(
            code=digest(Path(__file__)),
            report=REPORT,
            frozen=FROZEN,
            rows=r,
            counts=totals,
            hits=hits,
            n=len(rows),
            seeds=list(common.SEEDS),
        ),
    )
    print("REPORT", sha, hits)
    print("shared", totals["fresh"], totals["compile"])
    print("real", totals["real"])


if __name__ == "__main__":
    with worker_lock(OUT / "check.lock"):
        compute()
