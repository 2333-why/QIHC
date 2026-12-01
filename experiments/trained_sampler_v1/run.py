import argparse
from contextlib import ExitStack
import os
import signal
import subprocess
import sys
import time

from qihc.experiment_runtime.storage import load, worker_lock
from .data import RUN, ROLES, prepare


def gpu():
    import torch
    from experiments.dcp_transfer_v1.gpu import stop
    from .report import report

    devices = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if torch.cuda.device_count() != 4 or len(devices) != 4 or len(set(devices)) != 4:
        raise RuntimeError("Four visible GPUs required")

    def interrupt(*_):
        raise KeyboardInterrupt

    with worker_lock(RUN / "gpu.lock"), ExitStack() as stack:
        stack.callback(
            signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, interrupt)
        )
        live = {}
        (RUN / "logs").mkdir(exist_ok=True)
        for role, device in zip(ROLES, devices):
            if (RUN / f"done_{role}.json").exists():
                continue
            log = stack.enter_context((RUN / "logs" / f"{role}.log").open("ab"))
            p = subprocess.Popen(
                [sys.executable, "-m", __package__ + ".run", "worker", role],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            stack.callback(stop, p)
            live[role] = p
        while live:
            for role, p in list(live.items()):
                if p.poll() is None:
                    continue
                if p.returncode:
                    raise RuntimeError(
                        f"Worker failed: {role}, see {RUN}/logs/{role}.log"
                    )
                del live[role]
            if live:
                time.sleep(2)
        if not report():
            raise RuntimeError("Incomplete GPU evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "worker", "gpu", "report"))
    parser.add_argument("role", choices=ROLES, nargs="?")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "worker":
        from .gpu import worker

        worker(args.role)
    elif args.action == "gpu":
        gpu()
    else:
        from .report import report

        report()
