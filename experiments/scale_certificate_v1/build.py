"""Find compact integer upper-bound certificates. Only this module needs SciPy."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from experiments.scale_transfer_v1.audit import Source, check, sha
from .certificate import D, TYPES, bound, drafts, thresholds, value
from .verify import load_bounds, trials, summary


def witness(data):
    """Maximize the original draft on its small template to produce a witness."""
    linear, edges = data
    n = len(linear)
    check(
        n <= 24 and sum(map(abs, linear)) + sum(r for _, _, r in edges) < 2**30,
        "enumeration",
    )
    v = np.zeros(1 << n, np.int32)
    for i, coef in enumerate(linear):
        h = 1 << i
        new = v[h : 2 * h]
        np.add(v[:h], coef, out=new)
        for j, k, r in edges:
            if k == i:
                new.reshape((-1, 2, 1 << j))[:, 1, :] -= r
    mask = int(v.argmax())
    check(value(data, mask) == int(v[mask]), "base witness")
    return mask


def fit(data, mask, mode):
    """Minimize a sum of unary and edge maxima. The fit need not be optimal."""
    linear, edges = data
    n, m = len(linear), len(edges)
    low, high = thresholds(data)
    # lambda, alpha, beta, endpoint messages, vertex slack, edge slack.
    end = 1 + 2 * n + 2 * m
    vs, es = end, end + n
    dim = end + n + m
    obj = np.zeros(dim)
    obj[0] = -value(data, mask)
    obj[end:] = 1.0
    interval = (0, None) if mode == "stationary" else (0, 0)
    domains = (
        [(0, None)]
        + [interval] * (2 * n)
        + [(None, None)] * (2 * m + n)
        + [(0, None)] * m
    )
    constraints = np.zeros((2 * n + 3 * m, dim))
    rhs = np.zeros(2 * n + 3 * m)
    for i, c in enumerate(linear):
        constraints[2 * i, [vs + i, 1 + i]] = -1, -low[i]
        constraints[2 * i + 1, [vs + i, 0, 1 + n + i]] = -1, c, high[i]
    for t, (i, j, r) in enumerate(edges):
        a = 1 + 2 * n + 2 * t
        row = 2 * n + 3 * t
        constraints[2 * i + 1, a] = -1
        constraints[2 * j + 1, a + 1] = -1
        constraints[row, [es + t, a, 1 + j]] = -1, 1, r
        constraints[row + 1, [es + t, a + 1, 1 + i]] = -1, 1, r
        constraints[row + 2, [es + t, a, a + 1, 0, 1 + n + i, 1 + n + j]] = (
            -1,
            1,
            1,
            -r,
            -r,
            -r,
        )
        rhs[row : row + 2] = -1
    result = linprog(obj, A_ub=constraints, b_ub=rhs, bounds=domains, method="highs-ds")
    check(result.success, "no certificate proposal: " + result.message)
    params = [int(round(v * D)) for v in result.x[:end]]
    for i in range(1 + 2 * n):
        params[i] = max(0, params[i])
    ceiling = bound(data, mask, params, mode)
    check(abs(ceiling / D - result.fun) < 0.005, "proposal accuracy")
    return params, ceiling


def rows(source):
    for t, data in drafts(source):
        mask = witness(data)
        for mode in TYPES:
            coeff, upper = fit(data, mask, mode)
            yield dict(
                template=t,
                mode=mode,
                base_mask=mask,
                base_value=value(data, mask),
                denominator=D,
                numerator=upper,
                integer_coefficients=json.dumps(coeff, separators=(",", ":")),
            )


def write(target, name, records):
    text = io.StringIO()
    out = csv.DictWriter(text, fieldnames=list(records[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(records)
    data = text.getvalue().encode("utf-8")
    path = target / (name + ".csv")
    if path.exists():
        check(path.read_bytes() == data, "use an empty destination for other data")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print(name, len(records), sha(data), flush=True)


def run(folder, target):
    target.mkdir(parents=True, exist_ok=True)
    src = Source(folder)
    write(target, "scale_raw_certificates", list(rows(src)))
    caps = load_bounds(src, Source(target))
    scored = list(trials(src, caps))
    write(target, "scale_raw_limits", scored)
    print(json.dumps(summary(scored), ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.evidence, args.output)
