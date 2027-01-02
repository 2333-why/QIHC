"""The solver accepts a numerical program and a random seed only."""

from typing import NamedTuple
import numpy as np
from experiments.conditional_archive_v1.readout import prefix
from experiments.feedback_blocks_v1.kernel import heat, factors


class Program(NamedTuple):
    sense: str
    linear: tuple
    quadratic: tuple
    rows: tuple


def spec(program):
    return dict(
        variables=[dict(lower=0, upper=1) for _ in program.linear],
        objective=dict(
            sense=program.sense, linear=program.linear, quadratic=program.quadratic
        ),
        constraints=[dict(a=a, op=op, rhs=b) for a, op, b in program.rows],
        logic=[],
    )


def solve(program, seed, controls=True):
    """Return the completion, the single-site output and the sample-only output.

    No problem name, text, index, identifier, reference or supplied seed label.
    Every program, including a dense one, follows the same structural test.
    """
    m = spec(program)
    f = factors(m)
    dense = bool(np.all(f[1] | np.eye(len(program.linear), dtype=bool)))
    if dense:
        x = heat(m, f, "anonymous", seed, False, True)
        return (x, x, x) if controls else (x,), dense
    complete, last = prefix(m, f, "anonymous", seed, False, True)
    if not controls:
        return (complete,), dense
    raw, other = prefix(m, f, "anonymous", seed, False, False)
    if not np.array_equal(last, other):
        raise ValueError("record affected transition")
    local = heat(m, f, "anonymous", seed, False, True)
    return (complete, local, raw), dense
