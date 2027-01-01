"""Development-only paired timing on the same twelve reserved templates."""

from pathlib import Path
import os
from experiments.cut_compact_v1.pilot import measure, scale, SEED, LIMIT
from experiments.cut_profile_v1 import pilot as earlier
from experiments.confirm_v1.cohort import Seen
from qihc.experiment_runtime.storage import load, digest, worker_lock
from . import engine as e

ID = "E005-1.160"
ROOT = scale.base.BASE / "results/E005-1.160_order"
K = 8192


def inputs():
    repeat = Path(os.environ["QIHC_HOLDOUT"])
    files = {
        repeat
        / "graphs.json": "d8ee9cb55973f2de00185b7670a281c202e48f527b737702d3517a99046123c3",
        repeat.parent
        / "E005-1.153_factor"
        / "graphs.json": "baa0b8e1b62dabcaf41e8602afea880ad1c24ffc35f6ea49c6ffc38c46e244ae",
        scale.GRAPH: earlier.GRAPH_SHA,
    }
    accept = earlier.design.sparse_screen(Seen())
    for path, pin in files.items():
        e.need(digest(path) == pin, "reserved evaluation inputs")
        for g in load(path).values():
            e.need(accept(g["n"], g["edges"]), "overlap within evaluation sets")
    for name, _, _ in earlier.develop():
        _, n, d, q = name.rsplit("-", 3)
        g = earlier.design.draw(int(n), int(d), 0, int(q))
        e.need(accept(g["n"], g["edges"]), "develop/evaluation overlap")
        v = dict(n=g["n"], edges=[[i, j, 1] for i, j in g["edges"]])
        yield name, K * g["n"], earlier.cluster(name, v, g["n"], K)


def main():
    with worker_lock(ROOT / "worker.lock"):
        env = scale.setup(8)
        data = list(inputs())
        e.need(len(data) == 12, "cohort")
        plan = dict(
            id=ID,
            env=env,
            binary=e.build.check(),
            k=K,
            limit=LIMIT,
            seed=SEED,
            methods=list(e.METHODS),
            code=[digest(Path(x)) for x in (__file__, e.__file__)],
            hashes={k: scale.base.filekey(a) for k, n, a in data},
        )
        measure(ROOT, plan, e.METHODS, data, e.run, e.check)


if __name__ == "__main__":
    main()
