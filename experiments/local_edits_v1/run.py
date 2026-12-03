import argparse
from contextlib import ExitStack
import os
import signal
import subprocess
import sys
import time
from qihc.experiment_runtime.storage import worker_lock
from .data import DATASETS, RUN, prepare, verify


def launch():
    import torch
    from experiments.dcp_transfer_v1.gpu import stop

    devices = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if len(set(devices)) != 4 or len(devices) != 4 or torch.cuda.device_count() != 4:
        raise RuntimeError("Four GPUs required")

    def interrupt(*_):
        raise KeyboardInterrupt

    with worker_lock(RUN / "gpu.lock"), ExitStack() as clean:
        clean.callback(
            signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, interrupt)
        )
        verify()
        (RUN / "logs").mkdir(exist_ok=True)
        for tasks in (
            [ds + "_" + role for ds in DATASETS for role in ("model", "editor")],
            list(map(str, range(4))),
        ):
            with ExitStack() as phase:
                live = {}
                for task, device in zip(tasks, devices):
                    if (RUN / "done" / (task + ".json")).exists():
                        continue
                    log = phase.enter_context(
                        (RUN / "logs" / (task + ".log")).open("ab")
                    )
                    proc = subprocess.Popen(
                        [sys.executable, "-m", __package__ + ".run", "worker", task],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                    )
                    live[task] = proc
                    phase.callback(stop, proc)
                while live:
                    for task, proc in list(live.items()):
                        if proc.poll() is None:
                            continue
                        if proc.returncode:
                            raise RuntimeError(
                                f"Worker failed: {task}, see {RUN}/logs/{task}.log"
                            )
                        del live[task]
                    if live:
                        time.sleep(2)
        subprocess.run(
            [sys.executable, "-m", __package__ + ".run", "score"], check=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "gpu", "worker", "score"))
    parser.add_argument("task", nargs="?")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "gpu":
        launch()
    elif args.action == "worker":
        from .gpu import worker

        worker(args.task)
    else:
        from .score import finish

        finish()
