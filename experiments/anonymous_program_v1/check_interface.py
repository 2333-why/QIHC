"""Independently rebuild numeric stdin payloads from the immutable replay archive."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from .audit import permute, need
from .solve import result

SOURCE = "da17fe0fbc226a32b1be1c31f399a126d612fe5f9bedabd82773019486644f13"


def case(task):
    original, rr = task
    n, i = original["n"], original["index"]
    count = 0
    for s, rep in zip(range(4101, 4117), rr, strict=True):
        rng = np.random.default_rng([165, i, s])
        order = rng.permutation(n).tolist()
        for writer, m in enumerate(original["programs"]):
            y = rep["choices"][3 * writer]
            if m is None:
                need(y is None, "invalid program")
                continue
            need(rep["order"] == order, "order")
            q, _ = permute(m, order, rng)
            payload = json.loads(json.dumps(q._asdict()))
            ans = result(payload, s)
            x = ans["x"]
            need(
                sum(u << j for u, j in zip(x, order, strict=True)) == y,
                "interface decision",
            )
            expected = sum(v * x[j] for j, v in enumerate(q.linear))
            expected += sum(c * x[j] * x[k] for j, k, c in q.quadratic)
            need(expected == ans["objective"], "value")
            residual = []
            for row, op, b in q.rows:
                value = sum(c * u for c, u in zip(row, x, strict=True))
                lo = b if op in ("eq", "ge") else value
                hi = b if op in ("eq", "le") else value
                residual.append(max(0, value - hi, lo - value))
            need(
                ans["violations"] == residual
                and ans["feasible"] == (sum(residual) == 0),
                "score",
            )
            count += 1
    return count


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    need(hashlib.sha256(a.archive.read_bytes()).hexdigest() == SOURCE, "release")
    with ZipFile(a.archive) as z:
        programs, returns = [
            json.loads(z.read(t + ".json")) for t in ("cases", "returns")
        ]
    need(len(programs) == 432, "coverage")
    with ProcessPoolExecutor(a.workers) as pool:
        valid = sum(pool.map(case, zip(programs, returns, strict=True)))
    need(valid == (432 * 2 - 11) * 16, "count")
    print("CLI CHECKED", valid, "VALID", 432 * 2 * 16 - valid, "MISSING")
