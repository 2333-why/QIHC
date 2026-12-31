"""Retrospective sign check on every template, using previously saved decisions."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from experiments.scale_matched_v1.audit import unique
from experiments.scale_transfer_v1.audit import Source, check, pinned_inputs
from .verify import verify


def reverses(program, n, edges):
    """Maximizing a positive pair term after symmetry rewards uncut edges."""
    if program is None:
        return False
    obj = program["objective"]
    check(len(program["variables"]) == n and not program["constraints"], "cut")
    check(obj["sense"] in ("min", "max"), "sense")
    direction = 1 if obj["sense"] == "max" else -1
    pairs = {}
    for i, j, c in obj["quadratic"]:
        check(type(c) is int and 0 <= i < j < n and (i, j) not in pairs, "term")
        pairs[i, j] = direction * c
    return bool(edges) and pairs.keys() == edges.keys() and min(pairs.values()) > 0


def summarize(base, sft, limits):
    names = []
    for name, (n, _, w) in sorted(base.items()):
        if reverses(sft[name], n, w):
            check(set(w.values()) == {1}, "continued unit weights")
            names.append(name)
    check(bool(names), "no sign reversals")
    # Each template has exactly the same three seeds, so equal averaging
    # over these positions gives the mean of the per-template percentages.
    rows = unique(
        (r for r in limits if r["copies"] == "1024" and r["template"] in names),
        lambda r: (r["template"], int(r["seed"])),
    )
    check(set(rows) == {(t, s) for t in names for s in (101, 211, 307)}, "seeds")
    answers = {}
    for (name, seed), r in sorted(rows.items()):
        edges, cut = int(r["edges"]), int(r["cut"])
        check(r["clock"] == "inclusive" and r["cap_ms"] == "25", "deadline")
        check(0 <= cut <= edges == 1024 * len(base[name][2]), "edge counts")
        answers[name, seed] = Fraction(100 * cut, edges)
    return {
        "templates": names,
        "n": len(rows),
        "mean_cut_pct": float(sum(answers.values()) / len(rows)),
        "per_template_pct": {
            t: float(sum(v for (k, _), v in answers.items() if k == t) / 3)
            for t in names
        },
    }


def audit(src):
    # First reconstruct the role of every decision, including the original cut.
    verify(src, src)
    base = pinned_inputs(src)
    inputs = unique(
        (r for r in src.rows("prospective_programs") if r["writer"] == "sft"),
        lambda r: r["graph"],
    )
    check(inputs.keys() == base.keys(), "SFT coverage")
    sft = {t: json.loads(r["program"]) for t, r in inputs.items()}
    check(
        all((sft[t] is not None) == bool(int(r["parsed"])) for t, r in inputs.items()),
        "parse status",
    )
    return summarize(base, sft, src.rows("scale_raw_limits"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(audit(Source(cli.parse_args().evidence)), indent=2))
