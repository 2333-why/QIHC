"""Device-independent fixture selection, full signed cut decisions on disk."""

from pathlib import Path
from qihc.experiment_runtime.storage import digest, worker_lock
from experiments.cut_compact_v1.pilot import measure, inputs, scale, SEED, LIMIT
from . import engine

ID = "E005-1.151"
ROOT = scale.base.BASE / "results/E005-1.151_neutral"


def main():
    with worker_lock(ROOT / "worker.lock"):
        env = scale.setup(8)
        graphs = list(inputs())
        engine.need(
            len(graphs) == len({k for k, n, e in graphs}) == 12, "independent inputs"
        )
        plan = dict(
            id=ID,
            env=env,
            binary=engine.build.check(),
            code=digest(Path(__file__)),
            limit=LIMIT,
            seed=SEED,
            methods=list(engine.METHODS),
            hashes={name: scale.base.filekey(e) for name, n, e in graphs},
        )
        measure(ROOT, plan, engine.METHODS, graphs, engine.run, engine.check)


if __name__ == "__main__":
    main()
