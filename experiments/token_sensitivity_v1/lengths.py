"""Read-only grouping by recorded length. No truncation or hypothetical inference."""

from pathlib import Path
from experiments.blind_transfer_v1.common import digest, require
from experiments.blind_transfer_v1.replay import sealed
from experiments.token_accounting_v1 import study as old
from .study import OUT


def by_length(records, cap):
    rows = [r for r in records if r["tokens"] <= cap]
    return dict(
        questions=len(rows),
        parsed=sum(int(r["valid"]) for r in rows),
        generated=sum(r["tokens"] for r in rows),
        guided_hits=sum(sum(r["hits"]["full"]) for r in rows),
        highs_hits=sum(sum(r["hits"]["highs"]) for r in rows),
    )


def run():
    results = {}
    sources = {}
    for tag in ("base", "sft", "fresh"):
        rows = list(old.read(tag).values())
        sources[tag] = old.SOURCE[tag][1]
        require(
            len(rows) == 432 and all(0 <= r["tokens"] <= 4096 for r in rows), "coverage"
        )
        results[tag] = {
            str(limit): by_length(rows, limit)
            for limit in (662 + 256, 1536 + 256, 4096)
        }
    value = dict(sources=sources, code=digest(Path(__file__)), counts=results)
    print("lengths", sealed(OUT / "lengths.json", value), flush=True)


if __name__ == "__main__":
    run()
