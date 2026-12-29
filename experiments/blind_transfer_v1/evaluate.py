"""Run a single label or all checkpoints of a lane. No partial scoring."""

import sys
from .common import LANES, CHECKPOINTS, OUT, output, require
from .replay import archive, replay


def tags(args):
    labels = []
    for value in args:
        if value.isdigit():
            labels.extend(LANES[int(value)])
        else:
            require(value in CHECKPOINTS, "tag")
            labels.append(value)
    return list(dict.fromkeys(labels))


def status(selection):
    for t in selection or CHECKPOINTS:
        p = output(t)
        q = archive(t)
        state = []
        for f in (p / "frozen.json", q):
            state.append(
                str(sum(1 for x in f.parent.glob("[ni]*.json")))
                + ("*" if f.exists() else "")
            )
        print(
            t, *state, "scored" if (OUT / "reports" / (t + ".json")).exists() else "-"
        )
    print("* frozen checkpoint")


def main(mode, args):
    selection = tags(args)
    if mode == "status":
        return status(selection)
    if mode == "summarize":
        from .report import summarize

        require(not args, "summarize takes no tags")
        return summarize()
    require(selection and mode in ("replay", "report"), "action and labels required")
    for tag in selection:
        if mode == "replay":
            replay(tag)
        else:
            from .report import report

            report(tag)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
