import argparse
from .common import RUN


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="command", required=True)
    for cmd in ("prepare", "gpu", "finish", "status"):
        sub.add_parser(cmd)
    worker = sub.add_parser("worker")
    worker.add_argument("phase", choices=("draft", "judge"))
    worker.add_argument("shard", type=int, choices=range(4))
    args = cli.parse_args()
    if args.command == "prepare":
        from .prepare import prepare

        prepare()
    elif args.command == "gpu":
        from .gpu import launch

        launch()
    elif args.command == "worker":
        from .gpu import worker

        worker(args.phase, args.shard)
    elif args.command == "finish":
        from .score import finish

        finish()
    else:
        for stage in ("candidate", "frozen", "trained", "scored"):
            print(
                stage,
                sum(
                    1
                    for dataset in ("dcp", "nlco")
                    for _ in (RUN / stage / dataset).glob("*.json")
                ),
                "/ 990",
            )
        print("report", (RUN / "report.json").exists(), RUN)


if __name__ == "__main__":
    main()
