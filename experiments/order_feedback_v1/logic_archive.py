"""Complete E005-1.130's passive archive for binary programs with logic.

The ordinary policy dispatches logic to the single-site solver. The common
block observer excludes logic. Capture this already-selected fallback before
continuing with the original frozen replay. Never read the answer key here.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.sampler_transfer_v1 import search
from qihc.generic.solver_baselines import sampling
from qihc.generic.bounded import violations
from . import study
from .design import OUT, digest, require, sealed, worker_lock, value_digest

timing = study.core.timing


def observe(model, graph, seed, guided, expected):
    require(
        guided
        and model["logic"]
        and 8 <= len(model["variables"]) <= 31
        and all((v["lower"], v["upper"]) == (0, 1) for v in model["variables"]),
        "binary logic fallback only",
    )
    prefix, polish = [], []

    def capture(storage):
        def watch(m, x):
            require(m is model, "mixed model during observation")
            storage.append(x.copy())
            return violations(m, x)

        return watch

    require(
        sampling.violations is search.violations is violations, "nested observation"
    )
    with (
        patch.object(sampling, "violations", capture(prefix)),
        patch.object(search, "violations", capture(polish)),
    ):
        out = search.endpoints(model, "pbit", graph, seed)
    require(out["repaired"] == expected, "fallback endpoint mismatch")
    # The solver runs the 2048-step reference schedule. Its branch ending in
    # repair uses the first 1792 evaluations and replaces the other 256.
    full, tail = np.vstack(prefix), np.vstack(polish)
    require(
        len(full) == out["evaluations"] == 2048
        and out["prefix_evaluations"] == 1792
        and len(tail) == 256,
        "branch charge",
    )
    require(tail[0].tolist() == out["prefix"], "polish start")
    codes = timing.encode(np.vstack((full[:1792], tail)))
    require(
        len(codes) == 2048 and timing.encode([expected])[0] in codes,
        "fallback returned state absent",
    )
    return codes


def replay(programs, graph):
    m = programs["structural"]
    require(
        bool(m and m["logic"]) and all(p == m for p in programs.values()),
        "unchanged logic programs",
    )
    # Isolated, single-process observation. The normal solver still computes
    # its original endpoint independently before observe() sees each seed.
    with patch.object(timing, "trace", observe):
        data = study.replay(programs, graph)
    require(len(data["seeds"]) == 3 and len(data["pools"]) == 3, "one pool per seed")
    for p in data["seeds"]:
        ref = p["structural"]
        require(all(p[a] == ref for a in programs), "identical program returns")
        require(p["late"]["pool"] == ref["pool"], "same late archive")
    return data


def run():
    with worker_lock(OUT / "run.lock"):
        meta, cases, files, key = study.setup()
        checksums = {}
        versions = {
            f.name: digest(f)
            for f in (
                Path(__file__),
                Path(sampling.__file__),
                Path(search.__file__),
            )
        }
        for c in cases:
            q = c["id"]
            programs, rules, answers, _ = study.models(c, files[q], meta["code"])
            m = programs["structural"]
            if not m or not m["logic"]:
                continue
            require(not answers and not any(rules.values()), "unexpected logic query")
            data = replay(programs, c["graph"])
            item = dict(
                binding=study.bound(c, files[q], key),
                data=data,
                hash=value_digest(data),
                observation=versions,
            )
            checksums[q] = sealed(study.path(c), item)
            print("LOGIC", q, len(m["logic"]), checksums[q], flush=True)
        print(
            "OBSERVATION",
            sealed(
                OUT / "logic_observation.json",
                dict(key=key, observer=versions, decisions=checksums),
            ),
            flush=True,
        )


if __name__ == "__main__":
    run()
