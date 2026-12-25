"""CPU-only reporting for the locked Dec 23 run. Never rewrites decisions or scores."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from ..common import OUT, MAN, code, digest, load, run, worker_lock
from ..score import TAGS, path, write_report
from experiments.intervention_replay_v1.shared import version

BINDING = "fa43af7fb09a5e25050ac4b4bda2ed96ecb2635cf2fb76c0ccd958dfbe910159"


def recover(n, m, cases):
    d = run(n)
    k = 2 if n == 46 else 1
    rows = [c for c in cases if (c["dataset"] == "confirm") == (n != 49)]
    if len(rows) != (319 if n == 49 else 1200) or len({c["id"] for c in rows}) != len(
        rows
    ):
        raise ValueError("cohort")
    for i in range(k):
        if load(d / f"worker_{i}.json") != dict(
            manifest=BINDING, count=len(rows[i::k]), shards=k
        ):
            raise ValueError("worker")

    def checked(pair):
        c, files = pair
        if set(files) != set(TAGS[n]):
            raise ValueError("arms")
        for t, h in files.items():
            if digest(path(t, c)) != h:
                raise ValueError("prediction")
        z = load(d / "scores" / (c["id"] + ".json"))
        if z["files"] != files or z["manifest"] != BINDING:
            raise ValueError("score")
        return z

    with ThreadPoolExecutor(8) as pool:
        records = list(
            pool.map(checked, zip(rows, load(d / "frozen.json"), strict=True))
        )
    report = d / "report.json"
    if report.exists():
        raise FileExistsError(report)
    write_report(
        n,
        m,
        rows,
        records,
        report_revision=version(),
        reporter_sha=digest(Path(__file__)),
    )


def main():
    if digest(MAN) != BINDING:
        raise ValueError("wrong snapshot")
    m = load(MAN)
    # Only the report module changed. Compare all prediction-side files.
    expected = m["code"].copy()
    if (
        expected["score.py"]
        != "969a7e93dac3c041043728f6337c3f5878d337012f8496dcb10f38288723c5b0"
    ):
        raise ValueError("original scorer")
    expected["score.py"] = code()["score.py"]
    if expected != code():
        raise ValueError("source")
    for t in ("cases", "references"):
        if digest(OUT / (t + ".json")) != m[t]:
            raise ValueError(t)
    cases = load(OUT / "cases.json")
    for n in (46, 47, 48, 49):
        with worker_lock(run(n) / "score.lock"):
            if (run(n) / "report.json").exists():
                print("PRESERVED", n, digest(run(n) / "report.json"))
            else:
                recover(n, m, cases)


if __name__ == "__main__":
    main()
