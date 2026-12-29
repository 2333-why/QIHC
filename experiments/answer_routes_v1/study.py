"""Compare a vector to a program, holding question and checkpoint fixed."""

import sys
from pathlib import Path
import numpy as np

from experiments.blind_transfer_v1.common import BASE, OUT as WRITERS, require
from experiments.blind_transfer_v1.replay import sealed
from experiments.direct_planning_v1.audit import fetch, OUT as ANSWERS
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from qihc.experiment_runtime.storage import digest, load

DOC = Path(__file__).resolve().parents[2] / "docs/experiments/E005_posttraining"
ROOT = BASE / "results/E005-1.112_routes"
TAGS = ("base", "sft", "fresh", "llama", "qwen25", "qwen4", "gemma", "glm", "plan")
METHODS = ("full", "highs")
METRICS = ("hits", "feasible")


def contrast(cs, direct, program, valid):
    n = len(cs)
    require(direct.shape == (n,) and valid.shape == (n,), "one direct outcome")
    require(program.shape in ((n, 1), (n, 3)), "number of trials")
    require(all(np.isin(u, (0, 1)).all() for u in (direct, valid, program)), "binary")
    require(not program[valid == 0].any(), "success on invalid program")
    diff = program.astype(int) - direct.astype(int)[:, None]
    result = paired(cs, diff.mean(1))
    gain = int((diff > 0).sum())
    lost = int((diff < 0).sum())
    invalid = int((diff[valid == 0] < 0).sum())
    return dict(
        **result,
        direct=int(direct.sum()),
        program=int(program.sum()),
        trials=int(diff.size),
        gain=gain,
        loss=lost,
        loss_invalid=invalid,
        loss_valid=lost - invalid,
    )


def evaluate(direct, program):
    n = len(direct)
    ids = [(c["id"], c["family"]) for c in direct]
    require(ids == [(c["id"], c["family"]) for c in program], "item alignment")
    require(len({i[0] for i in ids}) == n == 432, "nonunique or missing items")
    valid = np.asarray([int(c["valid"]) for c in program])
    cs = [dict(id=c["id"]) for c in direct]
    trials = {}
    for k in METHODS:
        for m in METRICS:
            field = "hit" if m == "hits" else m
            right = np.asarray([r[field] for r in direct])
            left = np.asarray([r[m][k] for r in program])
            require(left.shape[1] == (1 if k == "highs" else 3), "search seeds")
            trials[k + "." + m] = contrast(cs, right, left, valid)
    return trials


def analyze(tag):
    writer = "base" if tag == "plan" else tag
    q = WRITERS / "reports" / (writer + ".json")
    h = load(DOC / "E005-1.71_summary_20261229_007.json")["reports"][writer]
    require(digest(q) == h, "writer file")
    p, rows, _ = fetch(tag)
    audit = load(ANSWERS / "audit" / (tag + ".json"))
    require(audit["source"] == digest(p) and audit["tag"] == tag, "answer audit")
    a = [r for r in rows if r["dataset"] == "novel"]
    w = [r for r in load(q)["rows"] if r["dataset"] == "novel"]
    tests = evaluate(a, w)
    for field in ("hit", "feasible"):
        require(
            sum(r[field] for r in a) == audit["counts"]["novel"][field], "audit check"
        )
    return dict(
        program=h,
        answer=digest(p),
        n=len(a),
        tests=tests,
        valid=[sum(int(r["valid"]) for r in x) for x in (a, w)],
        median_tokens=[float(np.median([r["tokens"] for r in x])) for x in (a, w)],
        median_seconds=[
            float(np.median([r[k] for r in x]))
            for x, k in ((a, "elapsed"), (w, "cost"))
        ],
    )


def adjust(results):
    for m in METRICS:
        family = [v["tests"][k + "." + m] for v in results.values() for k in METHODS]
        require(len(family) <= 18, "overrun")
        holm(family + [{"p": 1.0} for _ in range(18 - len(family))])


def main(args):
    require(args and set(args) <= set(TAGS) and len(set(args)) == len(args), "labels")
    labels = [k for k in TAGS if k in args]
    results = {t: analyze(t) for t in labels}
    adjust(results)
    ROOT.mkdir(parents=True, exist_ok=True)
    fn = "summary-" + "-".join(labels) + ".json"
    result = dict(
        labels=results,
        pending=[t for t in TAGS if t not in labels],
        tests_per_metric=18,
        code=digest(Path(__file__)),
    )
    print(fn, sealed(ROOT / fn, result))
    for t, g in results.items():
        print(
            t,
            [
                (k, round(100 * z["delta"], 2), round(z["holm"], 4))
                for k, z in g["tests"].items()
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1:])
