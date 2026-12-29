"""Test a shorter notes budget on exactly the same two-turn prompts."""

from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np

from experiments.blind_transfer_v1.common import digest, load, worker_lock, require
from experiments.blind_transfer_v1.replay import sealed
from experiments.direct_planning_v1 import run as original, audit
from experiments.feedback_routing_v1.score import holm
from experiments.paper_v1.score import paired
from experiments.token_accounting_v1 import study as costs

LIMIT = 662
OUT = costs.ROOT / "E005-1.116_short"
LOCK = OUT / "budget.json"


def choose_cap(lengths, target, maximum):
    # Each clipped note token is removed from the first completion and,
    # approximately, once from the second prompt. Fix the rule before sampling.
    def estimate(b):
        return sum(p + t - 2 * max(0, n - b) for p, t, n in lengths)

    candidates = [(abs(estimate(b) - target), b) for b in range(1, maximum + 1)]
    _, best = min(candidates)
    return best, estimate(best)


def budget():
    a, b = costs.read("base"), costs.read("two")
    costs.aligned(a, b)
    lengths = [(x["prompt"], x["tokens"], x["plan"]) for x in b.values()]
    target = sum(x["prompt"] + x["tokens"] for x in a.values())
    cap, prediction = choose_cap(lengths, target, 1536)
    require((cap, prediction, target) == (LIMIT, 842116, 842454), "fixed budget")
    return dict(
        limit=cap,
        estimated=prediction,
        target=target,
        tolerance=0.02,
        sources={k: costs.SOURCE[k][1] for k in ("base", "two")},
        code=[
            digest(Path(f))
            for f in (__file__, original.__file__, audit.__file__, costs.__file__)
        ],
    )


@contextmanager
def settings():
    # One standalone process per command. The shared launcher, prompts,
    # parser and validation code stay identical to the long-notes arm.
    old = original.OUT, original.CHECK, original.PLAN_LIMIT, audit.OUT
    require(
        original.PLAN_LIMIT == 1536
        and original.FINAL_LIMIT == 256
        and original.OUT != OUT,
        "unexpected parent study",
    )
    try:
        original.OUT = audit.OUT = OUT
        original.CHECK = OUT / "preflight.json"
        original.PLAN_LIMIT = LIMIT
        yield
    finally:
        original.OUT, original.CHECK, original.PLAN_LIMIT, audit.OUT = old


def deltas(program, baseline):
    costs.aligned(program, baseline)
    key = list(program)
    rows = [baseline[i] for i in key]
    tests = {}
    for k in ("full", "highs"):
        v = np.array([np.mean(program[i]["hits"][k]) - baseline[i]["hit"] for i in key])
        tests[k] = paired(rows, v)
        tests[k]["improved"] = int((v > 0).sum())
        tests[k]["worse"] = int((v < 0).sum())
    holm(list(tests.values()))
    return tests


def report():
    original.score()
    audit.audit("plan")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(original.check_model(), local_files_only=True)
    cs = original.cases()
    r = load(OUT / "report.json")
    b = costs.index(load(OUT / "rows.json"))
    a = costs.read("base")
    costs.aligned(a, b)
    flags = load(OUT / "audit/plan.json")["counts"]["novel"]
    require(
        flags["hit"] == r["counts"]["novel"]["hits"]
        and flags["feasible"] == r["counts"]["novel"]["feasible"],
        "independent scoring",
    )
    lengths = []
    for c in cs:
        i = c["id"]
        z = load(original.path(c))
        n = len(original.encode(tok, c))
        m = len(original.encode(tok, c, z["notes"]))
        v = b[i]
        require(
            n + m == v["prompt"]
            and v["plan"] <= LIMIT
            and v["final"] <= 256
            and v["plan"] + v["final"] == v["tokens"],
            "two-turn lengths",
        )
        lengths.append(
            dict(id=i, input1=n, output1=v["plan"], input2=m, output2=v["final"])
        )
    sha = sealed(OUT / "turns-rows.json", lengths)
    cost = costs.compare_pair(a, b, list(a))
    tests = deltas(a, b)
    ratio = cost["total"]["baseline"] / cost["total"]["cost"]
    s = dict(
        budget=digest(LOCK),
        report=digest(OUT / "report.json"),
        audit=digest(OUT / "audit/plan.json"),
        turns=sha,
        cost=cost,
        tests=tests,
        ratio=ratio,
        near=bool(abs(1 - ratio) <= load(LOCK)["tolerance"]),
    )
    print("PAIRED", sealed(OUT / "paired.json", s), ratio, tests)


def main(op):
    if op == "status":
        print(
            len(list((OUT / "predictions").glob("n*.json"))),
            (OUT / "frozen.json").is_file(),
            (OUT / "paired.json").is_file(),
        )
        return
    with worker_lock(OUT / "study.lock"), settings():
        if op == "preflight":
            v = budget()
            print("BUDGET", sealed(LOCK, v), v["limit"], v["estimated"])
            original.preflight()
        else:
            require(load(LOCK) == budget(), "sealed budget and scripts")
            {"gpu": original.gpu, "report": report}[op]()


if __name__ == "__main__":
    require(sys.argv[2:] in ([], ["base"]), "single checkpoint")
    main(sys.argv[1])
