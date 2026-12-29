"""Verify site archives and parse plain numerical records without extraction or execution."""

from pathlib import Path
import tarfile
import re
import numpy as np
from scipy.sparse import csr_matrix
from experiments.confirm_v1.assets import BASE, fetch
from qihc.experiment_runtime.storage import worker_lock, digest
from experiments.contract_feedback_v1.archive import require

DATA = BASE / "data/fair-cut-v1"
OUT = BASE / "results/E005-1.83-84_fair"
GRAPHS = DATA / "mac_all.tar.gz"
REFERENCE = DATA / "biqmaclib.tex"
URL = "https://biqmac.aau.at/"
G_SHA = "b001632015c4f420ab1b9489dfb6065a21505af44bb81f47ded2558b0656f372"
R_SHA = "71c82e7c7b7a8467d9ad71e3417acb502b7d3f0b6fe3520afb2d305d11b5e175"


def parse(text):
    z = np.fromstring(text.decode("ascii"), dtype=np.int64, sep=" ")
    n, m = z[:2].tolist()
    require(2 + 3 * m == len(z) and 60 <= n <= 400, "dimension")
    i, j, w = z[2:].reshape(-1, 3).T
    i, j = i - 1, j - 1
    require(np.all((i >= 0) & (i < n) & (j >= 0) & (j < n) & (i != j)), "edge index")
    a = csr_matrix(
        (np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n), dtype=np.int64
    )
    require(a.nnz == 2 * m, "repeated edges")
    a.eliminate_zeros()
    a.sort_indices()
    require(a.nnz > 0 and np.abs(a.data).sum() < 2**40, "scale")
    return a


def graphs():
    require(digest(GRAPHS) == G_SHA, "archive")
    result = {}
    with tarfile.open(GRAPHS, "r:gz") as tar:
        for entry in tar:
            if not entry.isfile():
                continue
            p = Path(entry.name)
            require(
                len(p.parts) == 2
                and p.parts[0] in ("ising", "rudy")
                and p.name not in result,
                "identity",
            )
            require(re.fullmatch(r"[\w.-]+", p.name) and entry.size < 2**23, "file")
            result[p.name] = parse(tar.extractfile(entry).read())
    require(len(result) == 178, "case count")
    return result


def targets(names):
    require(digest(REFERENCE) == R_SHA, "reference version")
    text = REFERENCE.read_text(encoding="latin1").replace("\\_", "_")
    pairs = re.findall(
        r"(?m)^((?:g05|pm1|w0|pw0|t2g|t3g|ising)[^ &]+)\s*&\s*(\d+)\s*\\\\", text
    )
    values = {k: int(v) for k, v in pairs}
    require(
        len(pairs) == len(values) == 178
        and set(values) == set(names)
        and min(values.values()) > 0,
        "identities",
    )
    return values


if __name__ == "__main__":
    with worker_lock(DATA / "prepare.lock"):
        fetch(GRAPHS, [URL + "library/tar_files/mac_all.tar.gz"], G_SHA)
        fetch(REFERENCE, [URL + "biqmaclib.tex"], R_SHA)
        gs = graphs()
        print(
            "INPUTS",
            len(gs),
            sum(z.shape[0] for z in gs.values()),
            sum(z.nnz // 2 for z in gs.values()),
        )
