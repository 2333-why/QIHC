"""Score only after complete archived predictions and decisions."""

import sys
from experiments.binary_language_v1 import frozen
from experiments.blind_transfer_v1.report import family
from .data import (
    OUT,
    LOCK,
    ARMS,
    STAGES,
    blind,
    folder,
    trained,
    config,
    digest,
    load,
    sealed,
    verify,
    require,
)

PAIRS = [
    ("guided", "full", a, k)
    for a, k in (
        ("sft", "full"),
        ("equal", "full"),
        ("guided", "raw"),
        ("guided", "local"),
    )
]


def summarize():
    _, cs = verify()
    hashes, counts, data = {}, {}, {}
    for a in ARMS:
        p = folder(a)
        _, key = frozen.manifest(p, config(a), cs)
        d = p / "decisions/frozen.json"
        f = p / "report.json"
        r = load(f)
        require(
            load(d)["binding"] == key
            and r["source"] == digest(d)
            and r["code"] == blind.code(["report.py"]),
            "frozen decisions",
        )
        require([v["id"] for v in r["rows"]] == [c["id"] for c in cs], "rows")
        hashes[a] = digest(f)
        counts[a] = r["overview"]
        data[a] = r["rows"]
    stats = family(data, PAIRS)
    require(len(stats) == 4 and all(stats.values()), "four tests")
    sha = sealed(
        OUT / "summary.json",
        dict(manifest=digest(LOCK), inputs=hashes, counts=counts, tests=stats),
    )
    print("SUMMARY", sha)
    for a, t in stats.items():
        print(a, t["left"], t["right"], round(100 * t["delta"], 3), t["holm"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "status":
        for a in STAGES:
            print(
                a,
                len(list((trained(a) / "steps").glob("*.json"))),
                *(frozen.status(folder(a)) if a in ARMS else []),
            )
    elif cmd == "summarize":
        summarize()
    else:
        require(cmd in ("replay", "report"), "action")
        _, cs = verify()
        for a in sys.argv[2:] or ARMS:
            (frozen.replay if cmd == "replay" else frozen.report)(
                folder(a), config(a), cs
            )
