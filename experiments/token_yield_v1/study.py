"""How many language-model tokens does one original optimum require?"""

from collections import Counter
from pathlib import Path
import numpy as np

from experiments.blind_transfer_v1.common import digest, load, require, worker_lock
from experiments.blind_transfer_v1.replay import sealed
from experiments.token_accounting_v1.study import ROOT, SEED, REPS, index

OUT = ROOT / "E005-1.122_yield"
DOCS = Path(__file__).resolve().parents[2] / "docs/experiments/E005_posttraining"
ARMS = ("raw_local", "raw", "local", "full")
STAGES = ("sft", "guided", "equal")
LOCKS = {
    "71_summary_20261229_007": "e1748e9400ae36e97ef65ca87a7f33a45116649cd47229202aab3774c3bd3925",
    "78_summary_20261229_001": "16d02a97f29ba01cb8e216d6498a2fd39e4e7a9c0412c6ebb83446c4056868e9",
    "101_guided_20261229_001": "cf007a1584b77a763c48195d46bfaf68272ae46895b0a3734da85afb9b50dd67",
    "101_sft_20261229_001": "6927fce59ac5398ed2bdaf411c9650377a818855f41aaf6e833a97835a239dbd",
    "101_equal_20261229_001": "a96c69a008dfecd95cbdecd72e5a83909342dc6e65bd356980f0dcb05af1d465",
}


def sources():
    docs = {}
    for key, sha in LOCKS.items():
        p = DOCS / ("E005-1." + key + ".json")
        require(digest(p) == sha, "manifest " + key)
        docs[key] = load(p)
    q32 = docs["71_summary_20261229_007"]["reports"]
    q4 = docs["78_summary_20261229_001"]["inputs"]
    for stage in STAGES:
        tag = "fresh" if stage == "guided" else stage
        yield "q32", stage, "main", f"E005-1.71-76_blind/reports/{tag}.json", q32[tag]
        ll = docs[f"101_{stage}_20261229_001"]["report"]
        yield "llama", stage, "17", f"E005-1.101_llama/{stage}/report.json", ll
    for stage in (*STAGES, "shuffle"):
        for seed in ("17", "29", "43"):
            f = f"E005-1.78_student/{seed}/reports/{stage}.json"
            yield "q4", stage, seed, f, q4[seed+"."+stage]


def observation(row):
    hit = []
    for arm in ARMS:
        v = row["hits"][arm]
        require(len(v) == 3 and all(x in (0, 1) for x in v), "three binary seeds")
        hit.append(sum(v))
    return [row["prompt"], row["tokens"], *hit]


def arrays():
    tables, files = {}, {}
    keys, geometry = None, None
    for model, stage, seed, path, sha in sources():
        p = ROOT / path
        require(digest(p) == sha, "changed report " + path)
        files[path] = sha
        rows = index(load(p)["rows"])
        strata = {i: (r["family"], r["n"], r["variant"]) for i, r in rows.items()}
        if keys is None:
            keys, geometry = sorted(rows), strata
            counts = Counter(strata.values())
            require(len(counts) == 36 and set(counts.values()) == {12}, "strata")
        require(geometry == strata, "question alignment")
        group = tables.setdefault(model, {}).setdefault(stage, {})
        require(seed not in group, "training seed")
        group[seed] = np.array([observation(rows[i]) for i in keys], dtype=np.int64)
    return keys, tables, files


def relative(test, control):
    # First row is the full panel. Remaining rows are paired resamples.
    require(test.shape == control.shape and (test > 0).all() and
            (control > 0).all(), "undefined ratio")
    ratio = 1 - test / control
    return {"reduction": float(ratio[0]),
            "ci95": np.quantile(ratio[1:], [0.025, 0.975]).tolist()}


def costs(totals):
    counts = totals[:, 2:]
    require((counts > 0).all(), "no hits in resample")
    tokens = totals[:, :2].sum(1)
    # Each program serves three search seeds. Average hit counts over them.
    return tokens, 3 * tokens[:, None] / counts


def summarize(tables, draws):
    result = {}
    for model, stages in tables.items():
        metrics, panel = {}, {}
        for stage, runs in stages.items():
            require(set(runs) == set(stages["sft"]), "paired training seeds")
            arr = np.stack(list(runs.values())).sum(0)
            require(len(arr) == draws.shape[1], "paired questions")
            total = arr.sum(axis=0)
            boot = arr[draws].sum(axis=1)
            token, unit = costs(np.vstack((total, boot)))
            n = len(arr) * len(runs)
            panel[stage] = dict(
                calls=n, input=int(total[0]), output=int(total[1]),
                hits=dict(zip(ARMS, map(int, total[2:]))), trials=3*n,
                per_hit=dict(zip(ARMS, map(float, unit[0]))),
                reduction={name: relative(unit[:, -1], unit[:, j])
                           for j, name in enumerate(ARMS[:-1])},
            )
            metrics[stage] = token, unit[:, -1]
        x, y = metrics["guided"]
        comparisons = {
            k: dict(tokens=relative(x, a), per_hit=relative(y, b))
            for k, (a, b) in metrics.items() if k != "guided"
        }
        result[model] = dict(stages=panel, continued_vs=comparisons)
    return result


def run():
    keys, tables, files = arrays()
    draws = np.random.default_rng(SEED).integers(0, len(keys), (REPS, len(keys)))
    summary = dict(
        code=digest(Path(__file__)), seed=SEED, draws=REPS, reports=files,
        questions=len(keys), models=summarize(tables, draws),
    )
    print(sealed(OUT / "report.json", summary))


if __name__ == "__main__":
    with worker_lock(OUT / "worker.lock"):
        run()
