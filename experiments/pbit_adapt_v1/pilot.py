"""Small CPU calibration using exact binary formulations; separate from model runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from pathlib import Path
from collections import Counter
from qihc.generic.bounded import objective, violations
from qihc.experiment_runtime.storage import save
from experiments.feedback_study_v1.data import make_case, FAMILIES
from .study import SEEDS, MODES, cpu_one
from .sampler import portfolio, key, ARMS


def trial(item):
    family, n, i = item
    s = 61226000 + FAMILIES.index(family) * 1000 + n * 20 + i
    c = make_case(family, n, s, "pilot", i)
    m = c.pop("gold")
    cid = c["id"]
    grid = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    fs = objective(m, grid[violations(m, grid).sum(1) == 0])
    opt = float((min if m["objective"]["sense"] == "min" else max)(fs))

    def hit(x):
        v, f = key(m, x)
        return int(v == 0 and float(objective(m, x)) == opt)

    scores = {}
    for exp in MODES:
        for k, states in cpu_one(exp, dict(case=c, model=m)).items():
            v = [hit(x) for x in states]
            if k in scores and v != scores[k]:
                raise ValueError("baseline changed")
            scores[k] = v
    solves = [portfolio(m, cid, t) for t in SEEDS]
    scores["pilot_rule"] = [hit(z["x"][z["rule"]]) for z in solves]
    scores["pilot_union"] = [max(map(hit, z["x"])) for z in solves]
    if scores["shared"] != [hit(z["x"][0]) for z in solves]:
        raise ValueError("branch")
    return dict(id=cid, family=family, optimum=opt, scores=scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    jobs = [(f, n, i) for f in FAMILIES for n in (10, 14) for i in range(10)]
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(trial, jobs, chunksize=2))
    summary = {
        k: sum(sum(z["scores"][k]) for z in results) for k in results[0]["scores"]
    }
    save(
        args.out, dict(cases=len(results), seeds=SEEDS, counts=summary, records=results)
    )
    print(len(results), summary)
