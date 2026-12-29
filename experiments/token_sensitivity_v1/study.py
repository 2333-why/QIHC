"""Paired, offline sensitivity analysis for original-problem optima."""

import sys
from pathlib import Path
import numpy as np
from experiments.token_accounting_v1 import study as old
from experiments.blind_transfer_v1.common import digest, load, require, worker_lock
from experiments.blind_transfer_v1.replay import sealed

ROOT = old.ROOT
OUT = ROOT / "E005-1.120_sensitivity"
SHORT = ROOT / "E005-1.116_short"
REV = ROOT / "E005-1.117_revision"
FROZEN = {
    "short": "daa6964e7ef93a8671182fec75dda0a155d1c941403fb72b9088c2f0f8c40f11",
    "short_turns": "f90fe2a989e28cf5fdec4ed6d5146c260a162b444c39f0e35bb33b1b52ff266c",
    "two_turns": "da70d702137d77c3320037ffdd154f3c583af4ea9b51a46437b016230218697b",
    "llama": "c008378bb3e487477e6f360b718a50c5e5973166a82444166df4360532d82245",
    "qwen25": "5d7782cf3acf976688bce54ee2ea6d0597a8a3b090b5bdaae9eb9af7419303c5",
    "qwen4": "e4158265530b7e2cacf0de521bd26c609f2856ac2f38e8a00b4dc75ceaca903f",
}


def value(path, sha):
    require(digest(path) == sha, "input revision: " + path.name)
    return load(path)


def draws(n):
    return np.random.default_rng(old.SEED).integers(0, n, (old.REPS, n))


def savings(new, prior, sample):
    require(
        len(new) == len(prior) and (new >= 0).all() and (prior >= 0).all(), "lengths"
    )
    sums = prior[sample].sum(1)
    require((sums > 0).all(), "empty ratio")
    ratio = 1 - new[sample].sum(1) / sums
    return dict(
        program=int(new.sum()),
        baseline=int(prior.sum()),
        saved=float(1 - new.sum() / prior.sum()),
        fewer=int((new < prior).sum()),
        same=int((new == prior).sum()),
        more=int((new > prior).sum()),
        ci95=np.quantile(ratio, [0.025, 0.975]).tolist(),
    )


def endpoints(x, y):
    # x = new input, new output. y = first input, second input, total output.
    # For fixed d, the ratio is a convex combination of two ratios.
    # Increasing the discount can only increase program / baseline.
    return np.maximum(x[..., 0] / y[..., 0], x[..., 1] / y[..., 2])


def success_cost(x, y, hits, baseline, sample):
    """Ratio of pooled cost per hit. Seeds are averaged inside a question."""
    require(len(x) == len(y) == len(hits) == len(baseline), "pair count")
    xp, yp = x.sum(0), y.sum(0)
    hp, hb = hits.sum(), baseline.sum()
    result = dict(program_hit_mass=float(hp), baseline_hits=int(hb))
    if min(hp, hb) <= 0:
        return dict(**result, per_hit=None)
    # The inverse cost-per-hit is the hit rate per unit text. If a
    # resampled baseline has zero hits its relative yield is exactly zero.
    tm = np.column_stack((x, y, hits, baseline))[sample].sum(1)
    require((tm[:, 5] > 0).all(), "bootstrap program has no successes")
    w = tm[:, 6] / tm[:, 5]
    return dict(
        **result,
        per_hit=dict(
            program=float(xp.sum() / hp),
            baseline=float(yp.sum() / hb),
            equal_ratio=float(xp.sum() / yp.sum() * hb / hp),
            max_ratio=float(endpoints(xp, yp) * hb / hp),
            max_ratio_ci95=np.quantile(
                endpoints(tm[:, :2], tm[:, 2:5]) * w, [0.025, 0.975]
            ).tolist(),
            equal_ratio_ci95=np.quantile(
                tm[:, :2].sum(1) / tm[:, 2:5].sum(1) * w, [0.025, 0.975]
            ).tolist(),
        ),
    )


def direct(program, baseline, turns=None):
    old.aligned(program, baseline)
    keys = list(program)
    require(len(keys) == old.N, "task count")
    sample = draws(len(keys))
    x = old.cost([program[i] for i in keys])[:, :2]
    if turns is not None:
        ts = {u["id"]: u for u in turns}
        require(len(turns) == len(keys) and ts.keys() == program.keys(), "turns")
        for i, r in baseline.items():
            t = ts[i]
            require(
                t["input1"] + t["input2"] == r["prompt"]
                and t["output1"] == r["plan"]
                and t["output2"] == r["final"]
                and t["output1"] + t["output2"] == r["tokens"],
                "ledger",
            )
        y = np.asarray(
            [[ts[i]["input1"], ts[i]["input2"], baseline[i]["tokens"]] for i in keys]
        )
    else:
        y = np.asarray(
            [[baseline[i]["prompt"], 0, baseline[i]["tokens"]] for i in keys]
        )
    require((y[:, 0] > 0).all() and y[:, 2].sum() > 0, "cost domain")
    b = np.array([baseline[i]["hit"] for i in keys])
    result = dict(
        n=len(keys),
        program_counts=x.sum(0).tolist(),
        answer_counts=y.sum(0).tolist(),
        nominal=savings(x.sum(1), y.sum(1), sample),
        first_only=savings(x.sum(1), y[:, 0] + y[:, 2], sample),
        full_input=savings(x[:, 0], y[:, 0] + y[:, 1], sample),
        output=savings(x[:, 1], y[:, 2], sample),
    )
    for arm, n in [("full", 3), ("highs", 1)]:
        flags = np.array([program[i]["hits"][arm] for i in keys])
        require(flags.shape == (old.N, n), "seed count")
        result[arm] = success_cost(x, y, flags.mean(1), b, sample)
    return result


def compact(tag):
    report = ROOT / "E005-1.95_binary" / tag / "report.json"
    lock = report.parent / "decisions/frozen.json"
    previous = ROOT / old.WRITER / (tag + ".json")
    prior = value(previous, FROZEN[tag])
    new = load(report)
    require(new["source"] == digest(lock), "compact freeze")
    result = dict(inputs=[digest(report), digest(previous)])
    for name, n in [("novel", 432), ("coil", 72)]:
        a, b = (
            [r for r in data["rows"] if r["dataset"] == name] for data in (new, prior)
        )
        require(len(a) == len(b) == len({v["id"] for v in a}) == n, "coverage")
        require(
            [(v["id"], v["family"]) for v in a] == [(v["id"], v["family"]) for v in b],
            "order",
        )
        x, y = old.cost(a), old.cost(b)
        sample = draws(n)
        result[name] = {
            k: savings(u, v, sample)
            for k, u, v in zip(("input", "output", "total"), x.T, y.T, strict=True)
        }
    return result


def run(tag):
    if tag == "general":
        writer = old.read("base")
        results = dict(inputs={k: old.SOURCE[k][1] for k in ("base", "two", "answer")})
        results["inputs"].update(
            {k: FROZEN[k] for k in ("short", "short_turns", "two_turns")}
        )
        results["short"] = direct(
            writer,
            old.index(value(SHORT / "rows.json", FROZEN["short"])),
            value(SHORT / "turns-rows.json", FROZEN["short_turns"]),
        )
        results["long"] = direct(
            writer,
            old.read("two"),
            value(old.OUT / "turns-rows.json", FROZEN["two_turns"]),
        )
        results["answer"] = direct(writer, old.read("answer"))
    elif tag == "revision":
        f = REV / "report.json"
        z = load(f)
        require(
            z["frozen"] == digest(REV / "predictions/frozen.json"), "frozen revision"
        )
        rows = old.index(value(REV / "rows.json", z["rows"]))
        results = dict(
            inputs=dict(base=old.SOURCE["base"][1], report=digest(f), rows=z["rows"]),
            revision=direct(old.read("base"), rows),
        )
    else:
        require(tag in ("llama", "qwen4", "qwen25"), "task")
        results = compact(tag)
    x = dict(
        task=tag,
        code=digest(Path(__file__)),
        seed=old.SEED,
        bootstrap=old.REPS,
        **results,
    )
    print(tag, sealed(OUT / (tag + ".json"), x), flush=True)


if __name__ == "__main__":
    with worker_lock(OUT / "worker.lock"):
        run(sys.argv[1])
