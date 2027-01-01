"""Dual optimum certificates. No search trajectory depends on this module."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import ortools
from experiments.meaning_joint_v1 import reference as ref
from . import design as d

OUTPUT = d.ROOT / "reference.json"


def prove(g):
    result = []
    for rule in (0, 1):
        problem = dict(g, mixed=g["mixed"] if rule else [])
        score, mask = ref.solve(problem)
        d.require(
            score == ref.subdivide(problem) == ref.value(g, mask, rule),
            "certificate mismatch",
        )
        result.append([score, mask])
    return result


def certify():
    with d.worker_lock(d.ROOT / "exact.lock"):
        _, graphs, _ = d.inputs()
        proof = {}
        with ProcessPoolExecutor(3) as pool:
            for key, out in zip(
                graphs, pool.map(prove, graphs.values(), chunksize=4), strict=True
            ):
                proof[key] = out
                if not len(proof) % 96:
                    print("PROVED", len(proof), flush=True)
        m = dict(
            panel=d.digest(d.LOCK),
            code=d.digest(Path(__file__)),
            reduction=d.digest(Path(ref.__file__)),
            ortools=ortools.__version__,
            maxima=proof,
        )
        print("BOTH", d.sealed(OUTPUT, m), 2 * len(proof))


if __name__ == "__main__":
    certify()
