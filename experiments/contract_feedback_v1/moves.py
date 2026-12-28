"""Replay a fixed language-model choice with or without neighborhood memory."""

from functools import lru_cache
from itertools import combinations
import numpy as np
from qihc.experiment_runtime.pbit_control import seed
from qihc.generic.bounded import violations, objective
from experiments.decision_audit_v1.policies import schedule
from experiments.local_probes_v1 import control


@lru_cache(maxsize=64)
def sphere(n, radius):
    # Cache small spheres only. Large mixed neighborhoods use lazy draws.
    return np.asarray(
        [sum(1 << i for i in js) for js in combinations(range(n), radius)],
        dtype=np.int64,
    )


def neighbors(x, n, op, seen, rng):
    """Return distinct unseen masks. A cached incumbent always occupies slot zero."""
    seen.add(x)
    out = [x]

    def put(z):
        z = int(z)
        if z not in seen:
            out.append(z)
            seen.add(z)

    def ordered(r):
        return iter(rng.permutation(sphere(n, r)))

    if op == 0:
        a, b = ordered(1), ordered(2)
        for _ in range(31):
            for it in (a, b) if len(out) % 2 == 1 else (b, a):
                for z in it:
                    if x ^ int(z) not in seen:
                        put(x ^ int(z))
                        break
                else:
                    continue
                break
            if len(out) == 32:
                break
    elif op in (1, 2):
        swap = op == 1 and x not in (0, (1 << n) - 1)
        for z in ordered(2 if op == 1 else 3):
            if not swap or (x & int(z)).bit_count() == 1:
                put(x ^ int(z))
                if len(out) == 32:
                    break
    elif op == 3:
        for _ in range(256):
            r = int(rng.integers(2, min(5, n) + 1))
            put(x ^ sum(1 << int(j) for j in rng.choice(n, r, replace=False)))
            if len(out) == 32:
                break
    else:
        raise ValueError("operator")
    missing = 32 - len(out)
    # Nearest non-exhausted Hamming shells, random order within each shell.
    for r in range(1, n + 1):
        if len(out) == 32:
            break
        for z in ordered(r):
            put(x ^ int(z))
            if len(out) == 32:
                break
    if len(out) != 32:
        raise ValueError("insufficient binary domain")
    return out, missing


def finish(m, start, cid, s, op, memory):
    """Six batches of 32. Starts at the archived best pilot, before projection."""
    x = start
    if not memory:
        for t, j in enumerate(schedule(op), 1):
            x, _ = control.batch(m, x, cid, s, j, t, 32)
        return x, 0
    if not 8 <= len(x) <= 32 or any(
        (v["lower"], v["upper"]) != (0, 1) for v in m["variables"]
    ):
        raise ValueError("requires 8 to 32 free bits")
    seen = set()
    k = sum(int(a) << i for i, a in enumerate(x))
    cols = np.arange(len(x))
    sign = 1 if m["objective"]["sense"] == "min" else -1
    total = 0
    for t, j in enumerate(schedule(op), 1):
        rng = np.random.default_rng(seed(cid, s, "probe141", j, t))
        codes, fallback = neighbors(k, len(x), j, seen, rng)
        total += fallback
        a = (np.asarray(codes)[:, None] >> cols) & 1
        v = violations(m, a).sum(axis=1)
        f = sign * objective(m, a)
        i = np.lexsort((np.arange(32), f, v))[0]
        k = codes[i]
        x = a[i].tolist()
    if len(seen) != 187:
        raise AssertionError("suffix budget")
    return x, total
