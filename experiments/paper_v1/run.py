import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from qihc.experiment_runtime.storage import digest, load, save, worker_lock
from .common import ARMS, BASE, MAN, lock, run, verify


def bind():
    m = verify()
    config = dict(
        manifest=digest(MAN),
        files={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
    )
    path = BASE / "runtime.json"
    with lock(BASE / "runtime.lock"):
        if path.exists() and load(path) != config:
            raise ValueError("Paper runtime changed")
        if not path.exists():
            save(path, config)
    return m


def launch(n):
    import torch
    from experiments.dcp_transfer_v1.gpu import stop

    k = torch.cuda.device_count()
    devices = os.getenv("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(k)))).split(",")
    if k < 1 or len(devices) != k or len(set(devices)) != k:
        raise RuntimeError("Unexpected device mapping")

    def interrupt(*_):
        raise KeyboardInterrupt

    folder = run(n)
    with worker_lock(folder / "launcher.lock"), ExitStack() as clean:
        clean.callback(
            signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, interrupt)
        )
        bind()
        print("preflight", n, k, flush=True)
        (folder / "logs").mkdir(exist_ok=True)
        for phase in ("train", "infer") if n == "130" else ("infer",):
            with ExitStack() as phase_stack:
                active = {}
                for i, d in enumerate(devices):
                    tag = f"{phase}-{i}-{k}"
                    if (folder / "done" / (tag + ".json")).exists():
                        continue
                    log = phase_stack.enter_context(
                        (folder / "logs" / (tag + ".log")).open("ab")
                    )
                    proc = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            __package__ + ".run",
                            "worker",
                            n,
                            phase,
                            str(i),
                            str(k),
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=d),
                    )
                    phase_stack.callback(stop, proc)
                    active[tag] = proc
                    print("started", tag, flush=True)
                while active:
                    for tag, proc in list(active.items()):
                        if proc.poll() is None:
                            continue
                        if proc.returncode:
                            raise RuntimeError(
                                f"{tag} failed, see {folder}/logs/{tag}.log"
                            )
                        del active[tag]
                    if active:
                        time.sleep(3)
        subprocess.run(
            [sys.executable, "-m", __package__ + ".run", "score", n], check=True
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action", choices=("prepare", "gpu", "worker", "score", "check")
    )
    parser.add_argument("experiment", nargs="?", choices=tuple(ARMS))
    parser.add_argument("extra", nargs="*")
    args = parser.parse_args()
    if args.action == "prepare":
        from .prepare import prepare

        prepare()
    elif args.action == "check":
        from .checks import preflight

        preflight(verify())
    elif args.experiment is None:
        parser.error("Experiment required")
    elif args.action == "gpu":
        launch(args.experiment)
    elif args.action == "worker":
        from .gpu import worker

        phase, i, k = args.extra
        worker(args.experiment, phase, int(i), int(k))
    else:
        from .score import finish

        bind()
        finish(args.experiment)


if __name__ == "__main__":
    main()
