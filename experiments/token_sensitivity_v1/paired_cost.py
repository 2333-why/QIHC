"""Count outcomes where one route costs strictly less and it alone succeeds.

Run as a module at the archive, or with --csv path/to/token_pairs.csv using
only the standard library. Both paths produce exactly the same counts.
"""

import argparse
import csv
import json
from pathlib import Path

ROUTES = ("direct", "revision", "short_notes", "two_turn")
REVISION_SHA = "074ed8b6d045558962af723ebe6e7e3a4d5055c8436ec55264fedb97135f7988"


def event(program_tokens, answer_tokens, hits, answer_hit, seeds):
    if min(program_tokens, answer_tokens, seeds) <= 0:
        raise ValueError("nonpositive total")
    if not 0 <= hits <= seeds or answer_hit not in (0, 1):
        raise ValueError("invalid hits")
    program = hits * (1 - answer_hit) if program_tokens < answer_tokens else 0
    answer = (seeds - hits) * answer_hit if program_tokens > answer_tokens else 0
    return program, answer, seeds - program - answer


def compare(rows, n=432):
    # The same program lengths and search outcomes must recur in all arms.
    panels = {k: {} for k in ROUTES}
    common = {}
    for route, i, p, a, g, h, b in rows:
        if not i or route not in panels or i in panels[route]:
            raise ValueError("route, question or duplicate")
        if common.setdefault(i, (p, g, h)) != (p, g, h):
            raise ValueError("program changed")
        panels[route][i] = p, a, g, h, b
    if len(common) != n or any(x.keys() != common.keys() for x in panels.values()):
        raise ValueError("incomplete questions")
    out = {}
    for route, panel in panels.items():
        values = list(panel.values())
        fewer = sum(p < a for p, a, *_ in values)
        more = sum(p > a for p, a, *_ in values)
        stats = dict(
            questions=n, fewer=fewer, more=more, same=n-fewer-more,
            program=sum(r[0] for r in values), answer=sum(r[1] for r in values),
            direct_hits=sum(r[-1] for r in values),
        )
        for key, j, seeds in (("guided", 2, 3), ("highs", 3, 1)):
            v = [event(r[0], r[1], r[j], r[4], seeds) for r in values]
            w, l, rest = map(sum, zip(*v))
            stats[key] = dict(program_only_cheaper=w, answer_only_cheaper=l,
                              other=rest, trials=n*seeds,
                              hits=sum(r[j] for r in values))
        out[route] = stats
    return out


def from_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["model"] != "Qwen3-32B":
                raise ValueError("checkpoint")
            p = int(r["program_input"]) + int(r["program_output"])
            a = int(r["baseline_input"]) + int(r["baseline_output"])
            if (p, a, a-p) != tuple(int(r[k]) for k in
                                    ("program_total", "baseline_total", "saved_tokens")):
                raise ValueError("inconsistent ledger")
            yield (r["baseline"], r["id"], p, a, int(r["program_guided_hits_of_3"]),
                   int(r["program_highs_hit"]), int(r["baseline_hit"]))


def archived():
    from .study import FROZEN, REV, SHORT, old, value
    writers = old.read("base")
    baseline = dict(
        direct=old.read("answer"),
        short_notes=old.index(value(SHORT / "rows.json", FROZEN["short"])),
        two_turn=old.read("two"),
        revision=old.index(value(REV / "rows.json", REVISION_SHA)),
    )
    for name, answers in baseline.items():
        old.aligned(writers, answers)
        for i, w in writers.items():
            a = answers[i]
            hits = w["hits"]
            if len(hits["full"]) != 3 or len(hits["highs"]) != 1:
                raise ValueError("trial count")
            yield (name, i, w["prompt"]+w["tokens"], a["prompt"]+a["tokens"],
                   sum(hits["full"]), hits["highs"][0], a["hit"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.csv:
        summary = compare(from_csv(args.csv))
        manifest = (Path(__file__).resolve().parents[2] /
                    "docs/experiments/E005_posttraining/E005-1.120_pairs_20261229_001.json")
        if manifest.exists() and summary != json.loads(manifest.read_bytes())["results"]:
            raise ValueError("ledger disagrees with archived results")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    from .study import OUT, FROZEN, old, digest, sealed
    v = dict(code=digest(Path(__file__)), sources={
        "program": old.SOURCE["base"][1], "direct": old.SOURCE["answer"][1],
        "short_notes": FROZEN["short"], "two_turn": old.SOURCE["two"][1],
        "revision": REVISION_SHA,
    }, results=compare(archived()))
    print(sealed(OUT / "pairs.json", v))


if __name__ == "__main__":
    main()
