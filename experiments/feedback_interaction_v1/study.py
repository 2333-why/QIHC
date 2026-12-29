"""Paired, additive interactions in frozen binary optimality outcomes."""

import argparse
from pathlib import Path

import numpy as np

from experiments.blind_transfer_v1.common import BASE, require
from experiments.blind_transfer_v1.replay import sealed
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from qihc.experiment_runtime.storage import digest, load

ART = BASE / "results"
DOC = Path(__file__).resolve().parents[2] / "docs/experiments/E005_posttraining"
OUT = ART / "E005-1.111_interaction"
PANELS = ("q32", "q4", "llama", "named")
SEEDS = (17, 29, 43)
CELLS = ("raw_local", "raw", "local", "full")


def sources(panel, arm):
    if panel == "q32":
        tag = "fresh" if arm == "guided" else arm
        sig = load(DOC / "E005-1.71_summary_20261229_007.json")["reports"][tag]
        f = ART / "E005-1.71-76_blind" / "reports" / (tag + ".json")
        require(digest(f) == sig, "32B row file changed")
        yield f
    elif panel == "q4":
        hashes = load(DOC / "E005-1.78_summary_20261229_001.json")["inputs"]
        for seed in SEEDS:
            f = ART / "E005-1.78_student" / str(seed) / "reports" / (arm + ".json")
            require(digest(f) == hashes[f"{seed}.{arm}"], "4B row file changed")
            yield f
    elif panel == "llama":
        root = ART / "E005-1.101_llama" / arm
        f = root / "report.json"
        require(load(f)["source"] == digest(root / "decisions/frozen.json"), "Llama")
        yield f
    elif panel == "named":
        tag = "fresh" if arm == "guided" else arm
        root = ART / "E005-1.86-88_named"
        f = root / "reports" / (tag + ".json")
        lock = root / "decisions" / tag / "frozen.json"
        require(load(f)["parent"] == digest(lock), "Named")
        yield f
    else:
        raise ValueError(panel)


def scores(rows, n, expected=None):
    ids = [v["id"] for v in rows]
    require(len(set(ids)) == len(rows) == n, "duplicates or missing")
    require(expected is None or expected == ids, "different questions or order")
    x = np.asarray([[v["hits"][k] for k in CELLS] for v in rows])
    require(x.shape == (n, 4, 3), "search seeds")
    require(np.isin(x, [0, 1]).all(), "outcome")
    return ids, x.astype(np.int64)


def interaction(x):
    # Subtract within a run before averaging to avoid counting rounding noise.
    a, b, c, d = x.sum(axis=2).T
    return (d - c - b + a) / x.shape[2]


def analyze(panel):
    n = 300 if panel == "named" else 432
    ids, counts, tests, hashes, effects = None, {}, {}, {}, {}
    for arm in ("sft", "guided"):
        arrays = []
        for f in sources(panel, arm):
            rows = load(f)["rows"]
            if panel != "named":
                rows = [v for v in rows if v["dataset"] == "novel"]
            ids, x = scores(rows, n, ids)
            arrays.append(x)
            hashes[str(f.relative_to(ART))] = digest(f)
        data = np.concatenate(arrays, axis=2)
        counts[arm] = dict(zip(CELLS, data.sum(axis=(0, 2)).tolist(), strict=True))
        effects[arm] = interaction(data)
    effects["change"] = effects["guided"] - effects["sft"]
    for k, xs in effects.items():
        tests[k] = paired([{"id": i} for i in ids], xs)
    return dict(
        n=n, trials=n * data.shape[2], counts=counts, inputs=hashes, tests=tests
    )


def adjust(results):
    family = [r for p in results.values() for r in p["tests"].values()]
    missing = 3 * (len(PANELS) - len(results))
    require(missing >= 0 and len(family) + missing == 12, "test count")
    holm(family + [{"p": 1.0} for _ in range(missing)])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama", action="store_true")
    parser.add_argument("--named", action="store_true")
    a = parser.parse_args()
    panels = ["q32", "q4"] + [k for k in PANELS[2:] if getattr(a, k)]
    results = {k: analyze(k) for k in panels}
    adjust(results)
    name = "summary-" + "-".join(panels) + ".json"
    out = dict(
        panels=results,
        pending=[k for k in PANELS if k not in panels],
        tests=12,
        grouping="id",
        code=digest(Path(__file__)),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    print(name, sealed(OUT / name, out))
    for k, v in results.items():
        print(
            k,
            [
                (a, round(100 * r["delta"], 2), round(r["holm"], 4))
                for a, r in v["tests"].items()
            ],
        )


if __name__ == "__main__":
    main()
