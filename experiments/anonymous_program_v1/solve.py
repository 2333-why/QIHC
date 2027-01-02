"""Solve a binary program supplied on standard input with the E005-1.165 kernel."""

import argparse
import json
import sys
from .kernel import Program, solve


def integer(v):
    if type(v) is not int:
        raise ValueError("coefficients, indices and bounds must be integers")
    return v


def array(v, length=None):
    if not isinstance(v, list) or (length is not None and len(v) != length):
        raise ValueError("expected an array of the declared size")
    return v


def parse(raw):
    if not isinstance(raw, dict) or set(raw) != set(Program._fields):
        raise ValueError("expected exactly sense, linear, quadratic and rows")
    if raw["sense"] not in ("min", "max"):
        raise ValueError("sense must be min or max")
    b = tuple(map(integer, array(raw["linear"])))
    n = len(b)
    if not n:
        raise ValueError("empty linear vector")
    q = []
    for term in array(raw["quadratic"]):
        i, j, w = map(integer, array(term, 3))
        if not (0 <= i < n and 0 <= j < n):
            raise ValueError("term index out of range")
        q.append((i, j, w))
    rows = []
    for item in array(raw["rows"]):
        coeff, op, rhs = array(item, 3)
        if op not in ("eq", "ge", "le"):
            raise ValueError("row operator must be eq, ge or le")
        rows.append((tuple(map(integer, array(coeff, n))), op, integer(rhs)))
    # The existing kernel accumulates integer coefficients in float64.
    if (
        max(
            sum(map(abs, b)) + 2 * sum(abs(w) for _, _, w in q),
            3 * sum((sum(map(abs, c)) + abs(r)) ** 2 for c, _, r in rows),
        )
        >= 2**53
    ):
        raise ValueError("integer magnitude exceeds exact working range")
    return Program(raw["sense"], b, tuple(q), tuple(rows))


def result(data, seed):
    p = parse(data)
    (x,), _ = solve(p, integer(seed), controls=False)
    x = list(map(int, x))

    def dot(coefs):
        return sum(a * u for a, u in zip(coefs, x, strict=True))

    f = dot(p.linear) + sum(w * x[i] * x[j] for i, j, w in p.quadratic)
    residual = []
    for a, op, rhs in p.rows:
        diff = dot(a) - rhs
        violation = abs(diff) if op == "eq" else max(0, diff if op == "le" else -diff)
        residual.append(violation)
    return dict(x=x, objective=f, violations=residual, feasible=not any(residual))


def unique(pairs):
    seen = {}
    for k, v in pairs:
        if k in seen:
            raise ValueError("duplicate field " + k)
        seen[k] = v
    return seen


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--seed", type=int, default=4101, help="search seed (default 4101)"
    )
    args = cli.parse_args()
    try:
        raw = json.load(sys.stdin, object_pairs_hook=unique)
        out = result(raw, args.seed)
    except ValueError as exc:
        cli.error(str(exc))
    print(json.dumps(out, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
