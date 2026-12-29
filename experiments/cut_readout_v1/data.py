"""Pin and validate all signed MaxCut instances in Stanford's Gset directory."""

import urllib.request
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from experiments.confirm_v1.assets import BASE
from experiments.contract_feedback_v1.archive import require
from qihc.experiment_runtime.storage import load, digest, worker_lock

SOURCE = "https://web.stanford.edu/~yyye/yyye/Gset/"
ROOT = BASE / "data/cut-readout-v1/gset"
OUT = BASE / "results/E005-1.79-80_cut"
HERE = Path(__file__).resolve().parent
INDEX = load(HERE / "gset.json")
SEEDS = (101, 211, 307, 401, 503)


def matrix(n, i, j, w):
    a = csr_matrix(
        (np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n), dtype=np.int32
    )
    a.sort_indices()
    require(
        a.nnz == 2 * len(i)
        and not np.any(a.diagonal())
        and set(a.data.tolist()) <= {1, -1},
        "simple signed graph",
    )
    return a


def graph(name):
    sha, n, m = INDEX[name]
    f = ROOT / name
    require(digest(f) == sha, "data digest " + name)
    numbers = np.fromstring(f.read_text(encoding="ascii"), sep=" ", dtype=np.int32)
    require(numbers.size == 2 + 3 * m and numbers[:2].tolist() == [n, m], "shape")
    triples = numbers[2:].reshape(-1, 3)
    i, j, w = triples.T
    require(
        np.all((i >= 1) & (j >= 1) & (i <= n) & (j <= n) & (i != j))
        and np.all(np.abs(w) == 1),
        "parse",
    )
    return matrix(n, i - 1, j - 1, w)


def fetch(name):
    f = ROOT / name
    if not f.exists():
        tmp = f.with_suffix(".part")
        for attempt in range(4):
            try:
                with urllib.request.urlopen(SOURCE + name, timeout=40) as r:
                    tmp.write_bytes(r.read())
                require(digest(tmp) == INDEX[name][0], "download digest " + name)
                tmp.replace(f)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)
    a = graph(name)
    return a.shape[0], a.nnz // 2, int(np.any(a.data < 0))


def prepare():
    with worker_lock(ROOT / "gset.lock"):
        require(
            list(INDEX) == ["G" + str(i) for i in [*range(1, 68), 70, 72, 77, 81]],
            "index",
        )
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(fetch, INDEX))
        require(np.sum(rows, axis=0).tolist() == [217800, 1009018, 36], "coverage")
        print(
            "READY",
            len(rows),
            np.sum(rows, axis=0).tolist(),
            digest(HERE / "gset.json"),
            flush=True,
        )


if __name__ == "__main__":
    prepare()
