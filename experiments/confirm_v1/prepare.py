from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from .common import (
    OUT,
    MAN,
    BASE,
    code,
    inputs,
    load,
    save,
    digest,
    model_files,
    worker_lock,
)
from .cohort import generate, exact
from experiments.intervention_replay_v1.shared import version


def prepare():
    with worker_lock(OUT / "prepare.lock"):
        if MAN.exists():
            print("READY", inputs(46)[0]["counts"], digest(MAN))
            return
        paper = BASE / "results/E005-1.28-30_paper"
        if (
            digest(paper / "manifest.json")
            != "321cffff5aa7afa59b5f220cd61afb58c2f79dea58cf7e64f655328df5cb6ac1"
        ):
            raise ValueError("parent")
        m = load(paper / "manifest.json")
        w = {k: m["weights"][v] for k, v in [("sft", "sft"), ("fresh", "nlco")]}
        checks = {k: m["files"][v] for k, v in w.items()}
        w.update(
            equal=str(paper / "E005-1.30/trained/nlco/equal/adapter.pt"),
            judge=str(
                BASE / "results/E005-1.38-39_feedback_routing/trained/adapter.pt"
            ),
        )
        checks.update(
            equal="12a0c373d210f5d3da9bf783bfed33df21d5539ca2faa6705393a01d6f9fd191",
            judge="1af7a527046b958444953ce53552e88743845b955e5225a6840121d6816d6841",
        )
        from pathlib import Path

        for k, v in w.items():
            if digest(Path(v)) != checks[k]:
                raise ValueError(k)
        rows, gold = zip(*generate())
        counts = Counter(r["dataset"] for r in rows)
        print("COUNTS", counts)
        if counts["confirm"] != 1200 or counts["shift"] != 180 or not counts["mutag"]:
            raise ValueError("cohort")
        prior = load(paper / "cases.json") + [
            x["case"] for x in load(paper / "nlco_train.json")["examples"]
        ]
        for key in ["question", "id"]:
            norm = lambda c: " ".join(c[key].lower().split())
            keys = set(map(norm, rows))
            if len(keys) != len(rows) or keys.intersection(map(norm, prior)):
                raise ValueError(key)
        save(OUT / "cases.json", rows)
        with ProcessPoolExecutor(6) as pool:
            vals = list(pool.map(exact, gold, chunksize=5))
        save(
            OUT / "references.json",
            {c["id"]: v for c, v in zip(rows, vals, strict=True)},
        )
        save(
            MAN,
            dict(
                revision=version(),
                code=code(),
                weights=w,
                hashes=checks,
                model=m["model"],
                model_files=model_files(Path(m["model"])),
                counts=counts,
                cases=digest(OUT / "cases.json"),
                references=digest(OUT / "references.json"),
            ),
        )
        print("READY", counts, digest(MAN))


if __name__ == "__main__":
    prepare()
