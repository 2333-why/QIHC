"""Compile both the original solvers and the observer of component flips."""

import hashlib
from pathlib import Path
from experiments.scale_cut_v1 import build as orig
from experiments.scale_matched_v1 import build as site
from experiments.scale_pool_v1 import build as pool
from qihc.experiment_runtime.storage import digest, worker_lock, load

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "components.cpp"


def fingerprint():
    key = hashlib.sha256((pool.fingerprint() + site.fingerprint()).encode())
    for f in [SOURCE, Path(__file__)]:
        key.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return key.hexdigest()[:16]


BUILD = orig.BASE / "native" / ("components-" + fingerprint())
LIB = BUILD / ("components." + orig.EXT)
if __name__ == "__main__":
    with worker_lock(BUILD.parent / "compile.lock"):
        for folder, source, lib, tag in (
            (orig.BUILD, orig.HERE / "native.cpp", orig.LIB, orig.fingerprint()),
            (site.BUILD, site.SOURCE, site.LIB, site.fingerprint()),
            (BUILD, SOURCE, LIB, fingerprint()),
        ):
            meta = folder / "built.json"
            folder.mkdir(parents=True, exist_ok=True)
            if not meta.exists():
                orig.compile_library(source, folder, lib, tag)
            record = load(meta)
            if record["binary"] != digest(lib) or record["source"] != tag:
                raise ValueError("changed binary")
            print(lib, record["binary"])
